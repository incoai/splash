import array
import concurrent.futures
import dataclasses
import itertools
import math
import queue
import random
import struct
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from tokenizers import Tokenizer, decoders, models

from dev.tests import native_peer
from dev.tests.server_fixtures import (
    FOREVER,
    READY,
    FakeFactory,
    FakeRuntime,
    StalledConsole,
    TextTokenizer,
    byte_alphabet,
    byte_backend,
    console_written,
    interface_drift,
    make_frontend,
    make_job,
    streamed,
)
from server import backend as backend_api
from server import constraints as generation_constraints
from server import diagnostics, runtime, supervision
from server import errors as api_errors
from server import protocol as wire
from server.chat_format import (
    FLINT,
    QWEN,
    QWEN_XML,
    THINK_END,
    THINK_START,
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
)
from server.output import (
    MAX_STOP_CHARACTERS,
    ReasoningSplitter,
    StreamingToolCallProjector,
    unmark,
)
from server.supervision import THRESHOLDS
from server.tool_schema import ToolPolicy


class DigitTokenizer:
    # Token ids up to 15 decode to their digits.
    backend_tokenizer = byte_backend({token: str(token) for token in range(16)})
    # Rendering ignores it; only the startup probe reads it.
    chat_template = "{%- for message in messages %}{{- message.content }}{%- endfor %}"

    @classmethod
    def decode(cls, token_ids, **_kwargs):
        return cls.backend_tokenizer.decode(list(token_ids))

    @staticmethod
    def convert_tokens_to_ids(_token):
        return None

    @staticmethod
    def apply_chat_template(_messages, **kwargs):
        rendered = ""
        if kwargs.get("add_generation_prompt"):
            rendered = "<|im_start|>assistant\n<think>\n"
            if not kwargs.get("enable_thinking", True):
                rendered += "\n</think>\n\n"
        return rendered if kwargs.get("tokenize") is False else [31, 32, 33]

    def __call__(self, _text, **_kwargs):
        return {"input_ids": [31, 32, 33]}


class FakeConstraint:
    def __init__(self, words_per_mask=2, *, commit_error=None, finish_error=None):
        self.words_per_mask = words_per_mask
        self.commit_error = commit_error
        self.finish_error = finish_error
        self.mask_calls = []
        self.committed = []
        self.finish_calls = 0

    def masks(self, simulation_tokens, parents):
        simulation_tokens = tuple(simulation_tokens)
        self.mask_calls.append((simulation_tokens, tuple(parents)))
        rows = len(simulation_tokens) + 1
        words = tuple(range(1, rows * self.words_per_mask + 1))
        return struct.pack(f"<{len(words)}I", *words), ()

    def commit(self, token_ids):
        if self.commit_error is not None:
            raise self.commit_error
        self.committed.append(tuple(token_ids))

    def finish(self):
        self.finish_calls += 1
        if self.finish_error is not None:
            raise self.finish_error


class FakeMatcher:
    """Records the batches a TokenConstraint consumes; accepts every one."""

    def __init__(self):
        self.consumed = []

    def consume_tokens(self, tokens):
        self.consumed.append(tuple(tokens))
        return True


class DrivenRuntime(FakeRuntime):
    """A runtime whose calls the test drives, and whose submit, status and
    close go as `mode` says."""

    def __init__(self, mode="normal", *, complete_on_close=True):
        super().__init__(manual=True)
        self.mode = mode
        self.complete_on_close = complete_on_close
        self.pending_limit = 8
        self.restart_count = 3
        self.status_calls = 0
        self.submit_attempts = 0
        self.submit_entered = threading.Event()
        self.release_submit = threading.Event()

    def submit(self, request, *, on_event=None, on_complete=None):
        self.submit_attempts += 1
        if self.mode == "pending_limit":
            raise runtime.PendingLimitExceeded("full")
        if self.mode == "raise_before_call":
            raise runtime.EngineUnhealthy("native process is not ready")
        if self.mode == "protocol_failure_before_call":
            raise runtime.ProtocolFatal("native sent more than one ReadyEvent")
        call = super().submit(request, on_event=on_event, on_complete=on_complete)
        if self.mode == "block_after_call":
            self.submit_entered.set()
            if not self.release_submit.wait(2.0):
                raise TimeoutError("test did not release blocked submit")
        if self.mode == "complete_inline":
            call.complete(result=success_result(call))
        if self.mode == "complete_then_raise":
            call.complete(error=runtime.EngineUnhealthy("native write failed"))
            raise runtime.EngineUnhealthy("native write failed")
        return call

    def status(self, timeout=5.0, *, fail_unanswered=False):
        self.status_calls += 1
        if self.mode == "status_timeout":
            raise TimeoutError("native status response timed out")
        if self.mode == "status_timeout_once":
            self.mode = "normal"
            raise TimeoutError("native status response timed out")
        return super().status(timeout, fail_unanswered=fail_unanswered)

    def close(self):
        if self.complete_on_close and not self.closed:
            for call in self.calls:
                call.complete(error=runtime.RuntimeClosed("runtime is closed"))
        super().close()


def success_result(
    call,
    *,
    reason=wire.FinishReason.STOP,
    tokens=(),
    deduplicated=0,
    speculation=(0, 0, 0),
):
    return wire.DoneEvent(
        call.request_id,
        reason,
        4,
        len(tokens),
        1_250,
        2_500,
        4_000,
        (),
        deduplicated,
        *speculation,
    )


class NativeBackendContractTests(unittest.TestCase):
    def make_transport(self, runtime=None):
        runtime = runtime or DrivenRuntime()
        transport = backend_api.NativeBackend(
            runtime, DigitTokenizer(), lambda _record: None
        )
        self.addCleanup(transport.close)
        return transport, runtime

    def wait_for_recovery(self, transport):
        deadline = time.monotonic() + 1.0
        while transport.recovery is not None and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertIsNone(transport.recovery)

    @staticmethod
    def terminal(job, timeout=1.0):
        while True:
            event = job.events.get(timeout=timeout)
            if event[0] in ("done", "error"):
                return event

    def test_job_maps_to_generation_request_and_mask_has_anchor_row(self):
        constraint = FakeConstraint(words_per_mask=2)
        transport, runtime = self.make_transport()
        job = make_job(constraint=constraint, temperature=0.6)

        transport.submit(job)
        request = runtime.calls[0].request
        frame = request.frame
        self.assertEqual(frame.prompt_tokens, array.array("I", (11, 12, 13, 14)))
        self.assertEqual(frame.logical_max_output_tokens, 37)
        self.assertEqual(frame.priority, wire.RequestPriority.FOREGROUND)
        self.assertEqual(frame.sampling, job.sampling)
        self.assertEqual(frame.seed, 0x123456789ABCDEF0)
        self.assertEqual(frame.constraint, wire.ConstraintMode.TOKEN_MASK)
        self.assertEqual(request.deadline, job.deadline)

        event = wire.MaskRequestEvent(
            runtime.calls[0].request_id, 91, 2, (5, 6), (wire.NO_PARENT, 0)
        )
        self.assertEqual(
            request.mask_provider(event),
            (array.array("I", (1, 2, 3, 4, 5, 6)).tobytes(), ()),
        )
        self.assertEqual(constraint.mask_calls, [((5, 6), (wire.NO_PARENT, 0))])

    def test_mask_simulation_empty_and_eight_tokens_produce_one_and_nine_rows(self):
        constraint = FakeConstraint(words_per_mask=2)
        provider = backend_api.NativeBackend._mask_provider(
            make_job(constraint=constraint)
        )

        chain = (wire.NO_PARENT, *range(7))
        initial = wire.MaskRequestEvent(1, 20, 2, (), ())
        simulation = wire.MaskRequestEvent(1, 21, 2, tuple(range(8)), chain)
        self.assertEqual(provider(initial), (array.array("I", (1, 2)).tobytes(), ()))
        self.assertEqual(
            provider(simulation), (array.array("I", range(1, 19)).tobytes(), ())
        )
        self.assertEqual(constraint.mask_calls, [((), ()), (tuple(range(8)), chain)])

        with self.assertRaises(api_errors.ConstraintError):
            generation_constraints.TokenConstraint(None, READY).masks(
                tuple(range(9)), (wire.NO_PARENT, *range(8))
            )

    def test_release_weights_asks_the_engine_and_returns_its_status(self):
        transport, runtime = self.make_transport()
        snapshot = transport.release_weights()
        self.assertEqual(runtime.release_calls, 1)
        self.assertIs(snapshot["weights"]["released"], True)
        runtime.release_event = native_peer.status_event(
            weights={"released": False, "restores": 0, "restore_failures": 0}
        )
        # A busy engine leaves the weights loaded: the status says so.
        self.assertIs(transport.release_weights()["weights"]["released"], False)
        transport.closing = True
        with self.assertRaises(api_errors.APIError) as raised:
            transport.release_weights()
        self.assertEqual(raised.exception.status, 503)
        self.assertEqual(runtime.release_calls, 2)

    def test_http_fields_reach_native_generation_request(self):
        transport, runtime = self.make_transport()
        app = make_frontend(
            DigitTokenizer(), transport, "test-model", 128, 10, 2, vision=True
        )
        job = app.prepare(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "reasoning_effort": "none",
                "max_completion_tokens": 19,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 13,
                "presence_penalty": 1.5,
                "frequency_penalty": 0.5,
                "repetition_penalty": 1.05,
                "seed": 99,
                "priority": "background",
            },
            deadline=FOREVER,
        )

        transport.submit(job)
        frame = runtime.calls[0].request.frame
        self.assertEqual(frame.prompt_tokens, array.array("I", (31, 32, 33)))
        self.assertEqual(frame.logical_max_output_tokens, 19)
        self.assertEqual(frame.priority, wire.RequestPriority.BACKGROUND)
        self.assertEqual(
            frame.sampling,
            wire.SamplingParameters(0.7, 0.8, 13, 1.5, 0.5, 1.05),
        )
        self.assertEqual(frame.seed, 99)

    def test_adapter_through_real_runtime_serializes_request_frame(self):
        factory = FakeFactory()
        native = runtime.MultiplexedRuntime(
            process_factory=factory,
            pending_limit=4,
            eager_start=True,
        )
        transport, _runtime = self.make_transport(native)
        job = make_job(404, temperature=0.6)
        job.generation_prompt_tokens = 2
        job.flags = wire.RequestFlag.IGNORE_END_OF_SEQUENCE

        transport.submit(job)
        process = factory.processes[0]
        frame = process.stdin.wait_for(wire.RequestFrame)[0]
        self.assertEqual(frame.priority, wire.RequestPriority.FOREGROUND)
        self.assertEqual(frame.logical_max_output_tokens, 37)
        self.assertEqual(frame.prompt_tokens, array.array("I", (11, 12, 13, 14)))
        self.assertEqual(frame.generation_prompt_tokens, 2)
        self.assertEqual(frame.flags, wire.RequestFlag.IGNORE_END_OF_SEQUENCE)
        self.assertAlmostEqual(frame.sampling.temperature, 0.6)
        self.assertEqual(
            frame.sampling,
            wire.SamplingParameters(
                frame.sampling.temperature, 0.75, 17, 1.5, -0.25, 1.125, 0.125
            ),
        )
        self.assertEqual(frame.seed, 0x123456789ABCDEF0)
        self.assertEqual(frame.constraint, wire.ConstraintMode.NONE)
        self.assertGreater(frame.absolute_deadline_unix_micros, 0)
        self.assertGreater(frame.remaining_deadline_micros, 0)

        process.send(wire.StartEvent(frame.request_id, 0, 0))
        process.send(wire.TokensEvent(frame.request_id, 0, (7,)))
        process.send(
            wire.DoneEvent(
                frame.request_id, wire.FinishReason.STOP, 4, 1, 100, 200, 350, ()
            )
        )
        self.assertEqual(self.terminal(job)[0], "done")

    def test_request_without_a_deadline_reaches_the_engine_without_one(self):
        # Without --request-timeout only a request's own timeout sets one. A
        # request without either waits as long as a wait can, and the engine
        # gets the wire's maximum.
        factory = FakeFactory()
        native = runtime.MultiplexedRuntime(
            process_factory=factory,
            pending_limit=4,
            eager_start=True,
        )
        transport, _runtime = self.make_transport(native)
        app = make_frontend(
            DigitTokenizer(), transport, "test-model", 128, math.inf, 2, vision=True
        )
        self.assertEqual(app.request_deadline({"timeout": 5}, 10), 15)
        job = app.prepare(
            {"model": "test-model", "messages": [{"role": "user", "content": "hello"}]},
            deadline=FOREVER,
        )
        self.assertEqual(
            api_errors.remaining_request_time(job.deadline), threading.TIMEOUT_MAX
        )

        transport.submit(job)
        frame = factory.processes[0].stdin.wait_for(wire.RequestFrame)[0]
        self.assertEqual(frame.absolute_deadline_unix_micros, runtime._MAX_U64)

    def test_score_job_maps_to_score_only_request_and_returns_logits(self):
        factory = FakeFactory()
        native = runtime.MultiplexedRuntime(
            process_factory=factory,
            pending_limit=4,
            eager_start=True,
        )
        transport, _runtime = self.make_transport(native)
        job = make_job(404)
        job.max_new_tokens = 0
        job.sampling = wire.SamplingParameters()
        job.score_tokens = (101, 202, 303)

        transport.submit(job)
        process = factory.processes[0]
        frame = process.stdin.wait_for(wire.RequestFrame)[0]
        self.assertEqual(frame.score_tokens, (101, 202, 303))
        self.assertEqual(frame.logical_max_output_tokens, 0)

        process.send(wire.StartEvent(frame.request_id, 0, 0))
        process.send(
            wire.DoneEvent(
                frame.request_id,
                wire.FinishReason.STOP,
                4,
                0,
                100,
                0,
                350,
                (1.5, -2.25, 0.5),
            )
        )
        kind, result = self.terminal(job)
        self.assertEqual(kind, "done")
        self.assertEqual(result.option_logits, (1.5, -2.25, 0.5))
        self.assertEqual(result.completion_tokens, 0)

    def test_real_runtime_correlates_initial_and_verify_mask_rows(self):
        factory = FakeFactory()
        native = runtime.MultiplexedRuntime(
            process_factory=factory,
            pending_limit=4,
            eager_start=True,
        )
        transport, _runtime = self.make_transport(native)
        constraint = FakeConstraint(words_per_mask=2)
        job = make_job(405, constraint=constraint)

        transport.submit(job)
        process = factory.processes[0]
        request = process.stdin.wait_for(wire.RequestFrame)[0]
        self.assertEqual(request.constraint, wire.ConstraintMode.TOKEN_MASK)
        process.send(wire.StartEvent(request.request_id, 0, 0))

        process.send(wire.MaskRequestEvent(request.request_id, 71, 2, (), ()))
        initial = process.stdin.wait_for(wire.MaskResponseFrame)[0]
        self.assertEqual(initial.request_id, request.request_id)
        self.assertEqual(initial.mask_request_id, 71)
        self.assertEqual(initial.mask_words, array.array("I", (1, 2)).tobytes())

        # A verify block's tree: the anchor's two children, the first with a
        # subtree of its own, travel with their parents.
        simulation = tuple(range(100, 108))
        parents = (wire.NO_PARENT, 0, 1, 1, 3, 0, 5, 6)
        process.send(
            wire.MaskRequestEvent(request.request_id, 72, 2, simulation, parents)
        )
        verify = process.stdin.wait_for(wire.MaskResponseFrame, count=2)[1]
        self.assertEqual(verify.request_id, request.request_id)
        self.assertEqual(verify.mask_request_id, 72)
        self.assertEqual(verify.mask_words, array.array("I", range(1, 19)).tobytes())
        self.assertEqual(constraint.mask_calls, [((), ()), (simulation, parents)])

        process.send(
            wire.DoneEvent(
                request.request_id, wire.FinishReason.STOP, 4, 0, 100, 0, 150, ()
            )
        )
        self.assertEqual(self.terminal(job)[0], "done")

    def test_start_tokens_and_done_are_finalized_off_callback_path(self):
        constraint = FakeConstraint()
        transport, runtime = self.make_transport()
        job = make_job(constraint=constraint)
        transport.submit(job)
        call = runtime.calls[0]

        call.emit(wire.StartEvent(call.request_id, 2, 2))
        call.emit(wire.TokensEvent(call.request_id, 0, (7, 8)))
        call.complete(
            result=success_result(
                call, tokens=(7, 8), deduplicated=64, speculation=(14, 4, 2)
            )
        )

        self.assertEqual(job.events.get(timeout=1.0), ("start", None))
        self.assertEqual(job.events.get(timeout=1.0), ("text", "7"))
        self.assertEqual(job.events.get(timeout=1.0), ("text", "8"))
        kind, result = job.events.get(timeout=1.0)
        self.assertEqual(kind, "done")
        self.assertEqual(result.reason, "stop")
        self.assertEqual(result.cache.status, "hit")
        self.assertEqual(result.cache.deduplicated_tokens, 64)
        self.assertEqual(result.metrics["cache"]["deduplicated_tokens"], 64)
        self.assertEqual(
            result.metrics["speculation"],
            {"drafted_tokens": 14, "accepted_draft_tokens": 4, "cycles": 2},
        )
        self.assertEqual(result.prefill_tokens, 2)
        self.assertEqual(result.start_to_first_token_ms, 1.25)
        self.assertEqual(result.first_token_to_done_ms, 2.5)
        self.assertEqual(result.request_wall_ms, 4.0)
        self.assertEqual(constraint.committed, [(7, 8)])
        self.assertEqual(constraint.finish_calls, 1)
        self.assertFalse(transport.active)

    def test_a_console_that_stops_draining_holds_up_no_request(self):
        # A request's Started line is printed when the engine starts it, its
        # Done line when it completes. On a console that stops draining (a
        # paused terminal, an unread pipe) a write blocks; the console thread
        # makes it, so the reader thread still delivers every request's tokens
        # and the finalizer every request's completion.
        drained = threading.Event()
        factory = FakeFactory()
        native = runtime.MultiplexedRuntime(
            process_factory=factory, pending_limit=4, eager_start=True
        )
        transport = backend_api.NativeBackend(
            native, DigitTokenizer(), diagnostics.print_request
        )
        self.addCleanup(transport.close)
        # A failed assertion leaves the console drained for close.
        self.addCleanup(drained.set)
        console = StalledConsole(drained)
        job = make_job()
        with mock.patch("sys.stdout", console):
            transport.submit(job)
            process = factory.processes[0]
            frame = process.stdin.wait_for(wire.RequestFrame)[0]
            process.send(
                wire.StartEvent(
                    frame.request_id,
                    0,
                    0,
                    96,
                    reuse_end=wire.ReuseEnd.KV_WITHOUT_STATE,
                    reuse_end_tokens=96,
                )
            )
            process.send(wire.TokensEvent(frame.request_id, 0, (7,)))
            self.assertEqual(job.events.get(timeout=1.0), ("start", None))
            self.assertEqual(job.events.get(timeout=1.0), ("text", "7"))
            process.send(
                wire.DoneEvent(
                    frame.request_id, wire.FinishReason.STOP, 4, 1, 100, 200, 350, ()
                )
            )
            self.assertEqual(self.terminal(job)[0], "done")
            drained.set()
            console_written()
        lines = [line.split(" ", 1)[1] for line in console.getvalue().splitlines()]
        self.assertEqual(len(lines), 2)
        # Both name the request as the engine knows it.
        request = f"request {frame.request_id}"
        # The start says why its reuse stopped: KV matched past any state.
        self.assertEqual(
            lines[0],
            f"Started · {request} · input 4 · cached 0"
            " · reuse ended: KV matched 96 tokens past the last state",
        )
        self.assertEqual(
            (job.cache.reuse_end, job.cache.reuse_end_tokens), ("kv_without_state", 96)
        )
        self.assertTrue(
            lines[1].startswith(f"Done · {request} · input 4 · cached 0 · output 1")
        )

    def test_inline_completion_cannot_leave_stale_active_job(self):
        transport, _runtime = self.make_transport(DrivenRuntime("complete_inline"))
        job = make_job()

        transport.submit(job)
        self.assertEqual(self.terminal(job)[0], "done")
        self.assertFalse(transport.active)

    def test_completion_then_submit_error_delivers_exactly_one_terminal(self):
        transport, _runtime = self.make_transport(DrivenRuntime("complete_then_raise"))
        job = make_job()

        transport.submit(job)
        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual(error.status, 503)
        self.assertEqual(error.code, "runtime_unavailable")
        with self.assertRaises(queue.Empty):
            job.events.get(timeout=0.05)
        self.assertFalse(transport.active)

    def test_pre_admission_native_failure_is_refused_once_without_retry(self):
        # The engine died, or broke the protocol, after do_POST's own refusal
        # check passed.
        for mode in ("raise_before_call", "protocol_failure_before_call"):
            with self.subTest(mode=mode):
                runtime_client = DrivenRuntime(mode)
                runtime_client.ready = False
                transport, _runtime = self.make_transport(runtime_client)
                job = make_job()

                transport.submit(job)
                self.assertEqual(runtime_client.submit_attempts, 1)
                kind, error = self.terminal(job)
                self.assertEqual(kind, "error")
                self.assertEqual((error.status, error.code), (503, "engine_recovering"))
                self.assertFalse(transport.active)

    def test_pending_limit_does_not_leave_active_state(self):
        transport, _runtime = self.make_transport(DrivenRuntime("pending_limit"))
        job = make_job()

        self.assertIsNone(transport.submit(job))
        self.assertFalse(transport.active)
        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual(
            (error.status, error.message, error.code),
            (503, "request queue is full", "frontend_overloaded"),
        )

    def test_constraint_callback_error_cancels_and_maps_to_bad_request(self):
        constraint = FakeConstraint(
            commit_error=api_errors.ConstraintError("invalid token")
        )
        transport, runtime = self.make_transport()
        job = make_job(constraint=constraint)
        transport.submit(job)
        call = runtime.calls[0]

        call.emit(wire.TokensEvent(call.request_id, 0, (7,)))
        self.assertEqual(runtime.cancel_count, 1)
        call.complete(
            result=success_result(call, reason=wire.FinishReason.CANCELLED, tokens=(7,))
        )

        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual(error.status, 400)
        self.assertEqual(error.code, "constraint_error")

    def test_trailing_tokens_the_grammar_rejects_fail_the_request(self):
        constraint = FakeConstraint(
            finish_error=api_errors.ConstraintError("invalid token")
        )
        transport, runtime = self.make_transport()
        job = make_job(constraint=constraint)
        transport.submit(job)
        call = runtime.calls[0]

        call.emit(wire.TokensEvent(call.request_id, 0, (7,)))
        call.complete(result=success_result(call, tokens=(7,)))

        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual(error.status, 400)
        self.assertEqual(error.code, "constraint_error")

    def test_cancelled_request_skips_the_trailing_grammar_check(self):
        constraint = FakeConstraint(
            finish_error=api_errors.ConstraintError("invalid token")
        )
        transport, runtime = self.make_transport()
        job = make_job(constraint=constraint)
        transport.submit(job)
        call = runtime.calls[0]

        call.emit(wire.TokensEvent(call.request_id, 0, (7,)))
        call.complete(
            result=success_result(call, reason=wire.FinishReason.CANCELLED, tokens=(7,))
        )

        kind, result = self.terminal(job)
        self.assertEqual(kind, "done")
        self.assertEqual(result.reason, "cancelled")
        self.assertEqual(constraint.finish_calls, 0)

    def test_stop_sequence_end_skips_the_trailing_grammar_check(self):
        constraint = FakeConstraint(
            finish_error=api_errors.ConstraintError("invalid token")
        )
        transport, runtime = self.make_transport()
        job = make_job(constraint=constraint)
        job.stop_sequences = ("7",)
        transport.submit(job)
        call = runtime.calls[0]

        call.emit(wire.TokensEvent(call.request_id, 0, (7,)))
        call.complete(result=success_result(call, tokens=(7,)))

        kind, result = self.terminal(job)
        self.assertEqual(kind, "done")
        self.assertEqual(result.reason, "stop")
        self.assertEqual(result.stop_sequence, "7")
        self.assertEqual((runtime.stop_count, runtime.cancel_count), (1, 0))
        self.assertEqual(constraint.finish_calls, 0)

    def test_token_constraint_consumes_committed_batches_only_at_mask_or_finish(self):
        matcher = FakeMatcher()
        constraint = generation_constraints.TokenConstraint(matcher, READY)
        constraint.commit((7, 8))
        constraint.commit((9,))
        self.assertEqual(matcher.consumed, [])
        constraint.finish()
        self.assertEqual(matcher.consumed, [(7, 8), (9,)])

    def test_cancel_is_idempotent(self):
        transport, runtime = self.make_transport()
        job = make_job()
        transport.submit(job)

        transport.cancel(job)
        transport.cancel(job)
        self.assertTrue(job.cancelled.is_set())
        self.assertEqual(runtime.cancel_count, 1)

    def test_cancel_during_submit_is_sent_when_call_becomes_available(self):
        runtime = DrivenRuntime("block_after_call")
        transport, _runtime = self.make_transport(runtime)
        job = make_job()
        thread = threading.Thread(target=transport.submit, args=(job,))
        thread.start()
        self.assertTrue(runtime.submit_entered.wait(1.0))

        transport.cancel(job)
        runtime.release_submit.set()
        thread.join(1.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(runtime.cancel_count, 1)

    def test_close_can_own_terminal_while_submit_is_still_returning(self):
        runtime = DrivenRuntime("block_after_call")
        transport, _runtime = self.make_transport(runtime)
        job = make_job()
        submit_thread = threading.Thread(target=transport.submit, args=(job,))
        submit_thread.start()
        self.assertTrue(runtime.submit_entered.wait(1.0))
        close_thread = threading.Thread(target=transport.close)

        close_thread.start()
        close_thread.join(1.0)
        runtime.release_submit.set()
        submit_thread.join(1.0)

        self.assertFalse(close_thread.is_alive())
        self.assertFalse(submit_thread.is_alive())
        self.assertEqual(self.terminal(job)[0], "error")
        self.assertFalse(transport.active)

    def wait_until(self, done, what):
        deadline = time.monotonic() + 1.0
        while not done() and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertTrue(done(), what)

    def test_a_drain_lets_started_requests_finish_and_ends_the_rest(self):
        # The first stop signal's drain: a request the engine runs finishes
        # with its finish reason and usage; one still waiting, and one that
        # arrives, get the 503 server_shutdown at once.
        transport, driven = self.make_transport()
        running, waiting = make_job(101), make_job(102)
        transport.submit(running)
        transport.submit(waiting)
        run_call, wait_call = driven.calls
        run_call.emit(wire.StartEvent(run_call.request_id, 0, 0))
        left = []
        drainer = threading.Thread(target=lambda: left.append(transport.drain(2.0)))
        drainer.start()
        self.wait_until(
            lambda: wait_call.end_requested, "the waiting request was not ended"
        )
        self.assertFalse(run_call.end_requested)
        wait_call.complete(
            result=success_result(wait_call, reason=wire.FinishReason.CANCELLED)
        )
        kind, error = self.terminal(waiting)
        self.assertEqual(
            (kind, error.status, error.code), ("error", 503, "server_shutdown")
        )
        refusal = transport.refusal()
        self.assertEqual((refusal.status, refusal.code), (503, "server_shutdown"))
        late = make_job(103)
        transport.submit(late)
        kind, error = self.terminal(late)
        self.assertEqual((kind, error.code), ("error", "server_shutdown"))
        self.assertEqual(len(driven.calls), 2)
        self.assertTrue(drainer.is_alive())
        run_call.complete(result=success_result(run_call, tokens=(4, 5)))
        kind, result = self.terminal(running)
        self.assertEqual((kind, result.reason), ("done", "stop"))
        drainer.join(1.0)
        self.assertEqual(left, [0])

    def test_a_drain_ends_at_its_time_and_the_close_ends_what_still_runs(self):
        transport, driven = self.make_transport()
        job = make_job()
        transport.submit(job)
        call = driven.calls[0]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        started = time.monotonic()
        self.assertEqual(transport.drain(0.2), 1)
        self.assertGreaterEqual(time.monotonic() - started, 0.2)
        self.assertFalse(call.end_requested)
        transport.close()
        kind, error = self.terminal(job)
        self.assertEqual(
            (kind, error.status, error.code), ("error", 503, "server_shutdown")
        )

    def test_close_drains_runtime_terminal_before_stopping_finalizer(self):
        transport, _runtime = self.make_transport()
        job = make_job()
        transport.submit(job)

        transport.close()

        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual(error.status, 503)
        self.assertEqual(error.code, "server_shutdown")
        self.assertFalse(transport.finalizer.is_alive())
        self.assertFalse(transport.active)

    def test_close_owns_terminal_even_when_native_cancel_wins_race(self):
        transport, runtime = self.make_transport()
        job = make_job()
        transport.submit(job)
        call = runtime.calls[0]

        # The fake native side completes successfully as soon as close starts.
        # The HTTP contract must still report the shutdown that claimed this
        # active request, independent of which native terminal arrived first.
        original_close = runtime.close

        def close_with_done():
            call.complete(result=success_result(call))
            original_close()

        runtime.close = close_with_done
        transport.close()

        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual((error.status, error.code), (503, "server_shutdown"))
        self.assertFalse(transport.active)

    def test_a_request_the_engines_stop_ended_says_so_through_the_close(self):
        # A server whose engine stopped for good exits, and its close claims
        # the calls the failure is ending: their clients are owed why.
        transport, driven = self.make_transport()
        job = make_job()
        transport.submit(job)
        call = driven.calls[0]
        transport.stop_reason = "Splash stopped restarting the engine"
        original_close = driven.close

        def close_after_failure():
            call.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))
            original_close()

        driven.close = close_after_failure
        transport.close()

        kind, error = self.terminal(job)
        self.assertEqual(
            (kind, error.status, error.code, error.message),
            ("error", 500, "engine_failed", "Splash stopped restarting the engine"),
        )

    def test_a_request_not_yet_admitted_hears_why_the_engine_stopped(self):
        # The server closes as its engine's stop tells it to exit: a request
        # that arrives then is owed the reason too, not a retry.
        transport, _driven = self.make_transport()
        transport.stop_reason = "Splash stopped restarting the engine"
        transport.closing = True
        self.addCleanup(setattr, transport, "closing", False)
        refusal = transport.refusal()
        self.assertEqual((refusal.status, refusal.code), (500, "engine_failed"))
        job = make_job()
        transport.submit(job)
        kind, error = self.terminal(job)
        self.assertEqual(
            (kind, error.status, error.code), ("error", 500, "engine_failed")
        )
        with self.assertRaises(api_errors.APIError) as released:
            transport.release_weights()
        self.assertEqual(released.exception.code, "engine_failed")

    def test_close_does_not_wait_for_a_frame_being_written(self):
        # A writer stuck mid-frame holds the write lock for up to its write
        # budget; shutdown fails the calls and stops the engine without it.
        engine = runtime.MultiplexedRuntime(
            process_factory=FakeFactory(), eager_start=True
        )
        engine._thresholds = dataclasses.replace(engine._thresholds, write_progress=3.0)
        transport, _ = self.make_transport(engine)
        job = make_job()
        transport.submit(job)
        writing = threading.Event()
        written = threading.Event()

        def writer():
            with engine._write_lock:
                writing.set()
                written.wait(5)

        thread = threading.Thread(target=writer)
        thread.start()
        self.assertTrue(writing.wait(1))
        started = time.monotonic()
        try:
            transport.close()
            elapsed = time.monotonic() - started
        finally:
            written.set()
            thread.join(1)
        self.assertLess(elapsed, 1)
        kind, error = self.terminal(job)
        self.assertEqual((kind, error.code), ("error", "server_shutdown"))

    def test_close_fails_stranded_call_without_hanging_http_waiter(self):
        runtime = DrivenRuntime(complete_on_close=False)
        transport, _runtime = self.make_transport(runtime)
        job = make_job()
        transport.submit(job)

        transport.close()

        kind, error = self.terminal(job)
        self.assertEqual(kind, "error")
        self.assertEqual(error.status, 503)
        self.assertEqual(error.code, "server_shutdown")
        self.assertFalse(transport.finalizer.is_alive())
        self.assertFalse(transport.active)

    def test_native_ready_is_authoritative_and_malformed_status_fails_closed(self):
        transport, runtime = self.make_transport()
        runtime.status_event = wire.StatusJsonEvent(1, b"[]")
        self.assertFalse(transport.is_ready())

        # Native ready already folds in memory pressure and Metal health.
        runtime.status_event = native_peer.status_event(
            ready=False, memory_pressure="critical"
        )
        self.assertFalse(transport.is_ready())

        runtime.status_event = native_peer.status_event(ready="false")
        self.assertFalse(transport.is_ready())

        runtime.status_event = native_peer.status_event(memory_pressure=None)
        self.assertTrue(transport.is_ready())

        runtime.status_event = native_peer.status_event()
        self.assertTrue(transport.is_ready())
        self.assertEqual(runtime.status_calls, 5)

        runtime.status_event = wire.StatusJsonEvent(1, b'{"schema_version":3}')
        status = transport.status()
        self.assertFalse(status["ready"])
        self.assertIn("error", status["transport"])

    def test_status_reads_a_number_the_engine_wrote_as_null(self):
        # The engine writes a measurement that is not finite as null; a bare
        # NaN is not JSON and would fail the whole document closed.
        transport, runtime = self.make_transport()
        runtime.status_event = native_peer.status_event(
            loop={"max_tick_ms": None, "stall_budget_ms": 30000},
            weights={"idle_release_seconds": None, "released": False},
        )
        status = transport.status()
        self.assertTrue(status["ready"])
        self.assertNotIn("error", status["transport"])
        self.assertIsNone(status["loop"]["max_tick_ms"])
        self.assertIsNone(status["weights"]["idle_release_seconds"])

        runtime.status_event = wire.StatusJsonEvent(
            1,
            native_peer.status_event().json.replace(
                b'"ready":true', b'"ready":true,"loop":{"max_tick_ms":NaN}'
            ),
        )
        self.assertFalse(transport.status()["ready"])

    def test_status_adds_only_transport_accounting(self):
        transport, runtime = self.make_transport()
        status = transport.status()

        self.assertTrue(status["ready"])
        self.assertEqual(
            status["transport"],
            {
                "ready": True,
                "recovering": False,
                "stopped": False,
                "pending": 0,
                "pending_limit": 8,
                "restarts": 3,
                "last_crash_trace": None,
                "status_stale": False,
                "status_age_ms": 0.0,
            },
        )

    def test_busy_loop_keeps_last_readiness_until_status_is_unanswered_for_the_bound(
        self,
    ):
        runtime = DrivenRuntime()
        transport, _runtime = self.make_transport(runtime)
        clock = [100.0]
        with mock.patch.object(
            backend_api, "time", SimpleNamespace(monotonic=lambda: clock[0])
        ):
            self.assertTrue(transport.status()["ready"])
            runtime.mode = "status_timeout"

            status = transport.status(timeout=0.01)

            self.assertTrue(status["ready"])
            self.assertEqual(status["schema_version"], wire.STATUS_SCHEMA_VERSION)
            self.assertTrue(status["transport"]["status_stale"])
            # The transport itself is still live: launchers use this to tell a
            # busy engine from a missing server.
            self.assertTrue(status["transport"]["ready"])
            self.assertIsInstance(status["transport"]["status_age_ms"], float)
            self.assertEqual(
                status["transport"]["error"], "native status response timed out"
            )
            self.assertTrue(transport.is_ready())

            clock[0] += THRESHOLDS.status_answer
            status = transport.status(timeout=0.01)
            self.assertFalse(status["ready"])
            self.assertTrue(status["transport"]["status_stale"])
            self.assertFalse(transport.is_ready())

    def test_failed_engine_snapshot_is_not_ready_after_restart(self):
        native = DrivenRuntime()
        transport, _runtime = self.make_transport(native)
        self.assertTrue(transport.status()["ready"])
        native.mode = "status_timeout"
        with mock.patch.object(backend_api, "print_status"):
            transport._engine_failed(
                runtime.EngineUnhealthy("gpu fault"), 120.0, frozenset(), lambda: None
            )
            # The relaunch succeeds; its status refresh is not answered.
            self.wait_for_recovery(transport)
        self.assertTrue(native.ready)
        self.assertFalse(transport.status(timeout=0.01)["ready"])
        self.assertFalse(transport.is_ready())

    def test_late_status_answer_cannot_undo_an_engine_failure(self):
        native = DrivenRuntime()
        transport, _runtime = self.make_transport(native)
        self.assertTrue(transport.status()["ready"])
        decode = transport._decode_status_event
        answered = []

        def fail_after_the_answer(event):
            if not answered:
                answered.append(event)
                native.ready = False
                transport._engine_failed(
                    runtime.EngineUnhealthy("gpu fault"),
                    120.0,
                    frozenset(),
                    lambda: None,
                )
            return decode(event)

        with (
            mock.patch.object(
                transport, "_decode_status_event", side_effect=fail_after_the_answer
            ),
            mock.patch.object(backend_api, "print_status") as console,
        ):
            self.assertFalse(transport.status()["ready"])
            self.wait_for_recovery(transport)
        self.assertNotIn(mock.call("Engine restarted"), console.call_args_list)
        self.assertEqual(transport.engine_error, "gpu fault")
        self.assertFalse(transport.status_snapshot["ready"])
        # The relaunched engine is busy: the failed one's answer is no evidence.
        native.ready = True
        native.mode = "status_timeout"
        self.assertFalse(transport.status(timeout=0.01)["ready"])

    def test_answer_from_a_replaced_engine_is_not_evidence(self):
        native = DrivenRuntime()
        transport, _runtime = self.make_transport(native)
        native.status_event = native_peer.status_event(ready=False)
        self.assertFalse(transport.status()["ready"])
        status = native.status

        def relaunched_after_the_answer(*args, **kwargs):
            event = status(*args, **kwargs)
            # The engine that answered fails, and a relaunched one is Ready
            # before the answer is cached.
            native.restart_count += 1
            return event

        native.status_event = native_peer.status_event(ready=True)
        with mock.patch.object(
            native, "status", side_effect=relaunched_after_the_answer
        ):
            self.assertFalse(transport.status()["ready"])
        self.assertFalse(transport.status_snapshot["ready"])
        # The relaunched engine is busy: the replaced one's answer is no evidence.
        native.mode = "status_timeout"
        self.assertFalse(transport.status(timeout=0.01)["ready"])

    def test_skipped_probe_does_not_start_the_unanswered_clock(self):
        native = DrivenRuntime()
        transport, _runtime = self.make_transport(native)
        clock = [100.0]
        cached = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        cache_status = transport._cache_status

        def cache_then_hold_the_refresh(snapshot, restarts):
            cached_status = cache_status(snapshot, restarts)
            if threading.current_thread() is transport.recovery:
                cached.set()
                release.wait(2.0)
            return cached_status

        with (
            mock.patch.object(
                backend_api, "time", SimpleNamespace(monotonic=lambda: clock[0])
            ),
            mock.patch.object(
                transport, "_cache_status", side_effect=cache_then_hold_the_refresh
            ),
        ):
            self.assertTrue(transport.status()["ready"])
            native.mode = "status_timeout_once"
            self.assertTrue(transport.status()["ready"])
            self.assertTrue(cached.wait(1.0))
            # Skipped: the refresh has answered but its worker still runs.
            self.assertTrue(transport.status()["ready"])
            release.set()
            self.wait_for_recovery(transport)
            self.assertIsNone(transport.status_unanswered_since)
            clock[0] += THRESHOLDS.status_answer
            native.mode = "status_timeout_once"
            # One missed probe later on is a busy loop, not a wedged one.
            self.assertTrue(transport.status()["ready"])

    def test_answered_refresh_stops_the_unanswered_clock(self):
        native = DrivenRuntime()
        transport, _runtime = self.make_transport(native)
        clock = [100.0]

        def status(timeout, fail_unanswered=False):
            if fail_unanswered:
                # Answered, though not with a status this server reads.
                return wire.StatusJsonEvent(1, b"[]")
            raise TimeoutError("native status response timed out")

        self.assertTrue(transport.status()["ready"])
        with (
            mock.patch.object(
                backend_api, "time", SimpleNamespace(monotonic=lambda: clock[0])
            ),
            mock.patch.object(native, "status", side_effect=status),
        ):
            self.assertTrue(transport.status()["ready"])
            self.wait_for_recovery(transport)
            self.assertIsNone(transport.status_unanswered_since)
            clock[0] += THRESHOLDS.status_answer
            self.assertTrue(transport.status()["ready"])
            self.wait_for_recovery(transport)

    def test_malformed_status_fails_closed_while_the_loop_is_busy(self):
        native = DrivenRuntime()
        transport, _runtime = self.make_transport(native)
        self.assertTrue(transport.status()["ready"])
        native.mode = "status_timeout"
        self.assertTrue(transport.status()["ready"])
        self.wait_for_recovery(transport)
        self.assertIsNotNone(transport.status_unanswered_since)
        native.mode = "normal"
        native.status_event = wire.StatusJsonEvent(1, b"[]")
        self.assertFalse(transport.status()["ready"])

    def test_status_timeout_without_cache_keeps_type_stable(self):
        transport, _runtime = self.make_transport(DrivenRuntime("status_timeout"))

        status = transport.status(timeout=0.01)

        self.assertFalse(status["ready"])
        self.assertTrue(status["transport"]["status_stale"])
        self.assertEqual(status["transport"]["status_age_ms"], 0.0)

    def test_status_timeout_without_valid_cache_is_fail_closed(self):
        runtime = DrivenRuntime("status_timeout")
        transport, _runtime = self.make_transport(runtime)
        self.assertFalse(transport.is_ready())

    def test_timed_out_status_keeps_one_background_refresh_alive(self):
        runtime = DrivenRuntime()
        transport, _runtime = self.make_transport(runtime)
        self.assertTrue(transport.status()["ready"])
        runtime.mode = "status_timeout_once"

        stale = transport.status(timeout=0.01)
        self.assertTrue(stale["transport"]["status_stale"])
        self.wait_for_recovery(transport)
        refreshed = transport.status()
        self.assertFalse(refreshed["transport"]["status_stale"])
        self.assertTrue(refreshed["ready"])

    def test_close_waits_for_the_recovery_worker_to_start(self):
        transport, _runtime = self.make_transport(DrivenRuntime("status_timeout_once"))
        starting = threading.Event()
        release_start = threading.Event()
        closing = threading.Event()
        closed = threading.Event()
        errors = []
        start = threading.Thread.start

        def gated_start(thread):
            if thread.name == "splash-engine-recovery":
                starting.set()
                if not release_start.wait(2.0):
                    raise TimeoutError("test did not release the worker start")
            return start(thread)

        def status():
            try:
                transport.status(timeout=0.01)
            except BaseException as error:
                errors.append(error)

        def close():
            closing.set()
            try:
                transport.close()
            except BaseException as error:
                errors.append(error)
            finally:
                closed.set()

        status_thread = threading.Thread(target=status)
        close_thread = threading.Thread(target=close)
        try:
            with mock.patch.object(threading.Thread, "start", gated_start):
                status_thread.start()
                self.assertTrue(starting.wait(1.0))
                close_thread.start()
                self.assertTrue(closing.wait(1.0))
                self.assertFalse(closed.wait(0.05))
                release_start.set()
                status_thread.join(1.0)
                close_thread.join(1.0)
            self.assertFalse(status_thread.is_alive())
            self.assertFalse(close_thread.is_alive())
            self.assertEqual(errors, [])
            self.assertFalse(transport.finalizer.is_alive())
        finally:
            release_start.set()
            for thread in (status_thread, close_thread):
                if thread.ident is not None:
                    thread.join(2.0)
            transport.close()
            # Keep this regression's fixture bounded even if close regresses.
            if transport.finalizer.is_alive():
                transport.terminals.put(None)
                transport.finalizer.join(1.0)

    def test_failed_status_thread_start_releases_refresh_ownership(self):
        transport, native = self.make_transport(DrivenRuntime("status_timeout"))
        with mock.patch.object(
            threading.Thread, "start", side_effect=RuntimeError("cannot start thread")
        ):
            status = transport.status(timeout=0.01)
            self.assertFalse(status["ready"])
            self.assertTrue(status["transport"]["status_stale"])
        self.assertIsNone(transport.recovery)
        self.assertTrue(transport.refresh_due)

        refreshed = threading.Event()

        def status(timeout, fail_unanswered=False):
            if not fail_unanswered:
                raise TimeoutError("native status response timed out")
            refreshed.set()
            return native.status_event

        with mock.patch.object(native, "status", side_effect=status):
            # The next probe starts the refresh still owed.
            transport.status(timeout=0.01)
            self.assertTrue(refreshed.wait(1.0))
            transport.close()
        self.assertFalse(transport.finalizer.is_alive())

    def test_runtime_errors_map_to_stable_http_statuses(self):
        cases = (
            (
                runtime.RequestFailed(1, b"invalid_sampling", b"sampling is invalid"),
                (400, "invalid_sampling"),
            ),
            (
                runtime.RequestFailed(1, b"deadline_exceeded", b"deadline elapsed"),
                (504, "request_timeout"),
            ),
            (
                runtime.RequestFailed(1, b"temporarily_busy", b"retry", retryable=True),
                (503, "temporarily_busy"),
            ),
            (
                runtime.RequestFailed(1, b"invalid_count", b"too many score tokens"),
                (400, "invalid_count"),
            ),
            (runtime.EngineUnhealthy("gpu failed"), (503, "runtime_unavailable")),
            (runtime.ProtocolFatal("bad frame"), (503, "runtime_unavailable")),
            (
                runtime.MaskComputationFailed("grammar has no valid token"),
                (400, "constraint_error"),
            ),
            (
                runtime.MaskComputationFailed("queue is full", retryable=True),
                (503, "runtime_busy"),
            ),
        )
        for native, expected in cases:
            with self.subTest(native=native):
                error = backend_api.NativeBackend._api_error(native)
                self.assertEqual((error.status, error.code), expected)

    def test_a_deadline_is_worded_alike_wherever_it_is_met(self):
        # The engine's own wording reached a plain Messages answer, the
        # server's a stream's.
        errors = [
            backend_api.NativeBackend._api_error(native)
            for native in (
                runtime.RequestFailed(
                    1, b"deadline_exceeded", b"request deadline exceeded"
                ),
                TimeoutError(),
            )
        ]
        self.assertEqual(
            {(error.status, error.code, error.message) for error in errors},
            {(504, "request_timeout", "request timed out")},
        )

    def test_fakes_offer_the_interfaces_they_stand_in_for(self):
        for fake, real in (
            (DrivenRuntime(), runtime.MultiplexedRuntime),
            (FakeConstraint(), generation_constraints.TokenConstraint),
        ):
            with self.subTest(fake=type(fake).__name__):
                self.assertEqual(interface_drift(fake, real), [])


class RelaunchingRuntime(DrivenRuntime):
    """A DrivenRuntime the test fails, whose relaunch waits for the test to
    put its outcome: None for Ready, "dead" for an engine that exited just
    after its Ready, a callable to call at Ready, or the error the relaunch
    raises. In raise_before_call mode its submit first marks the engine not
    ready, as an engine that failed again between Ready and the submit would
    be."""

    def __init__(self):
        super().__init__()
        self.outcomes = queue.Queue()

    def fail(self, served=1.0):
        """Fail the engine after Ready, as the runtime reports it to its
        listener, the backend."""
        self.ready = False
        self.on_engine_failure(
            runtime.EngineUnhealthy("native protocol reached EOF"),
            served,
            frozenset(),
            None,
        )

    def wait_ready(self, timeout=None):
        outcome = self.outcomes.get(timeout=3)
        if outcome == "dead":
            # Ready, then exited before its failure reached the listener.
            self.ready = False
            return False
        if callable(outcome):
            # Ready, and the test told as wait_ready returns.
            self.ready = True
            outcome()
            return True
        if outcome is not None:
            raise outcome
        self.ready = True
        return True

    def submit(self, request, *, on_event=None, on_complete=None):
        if self.mode == "raise_before_call":
            self.ready = False
        return super().submit(request, on_event=on_event, on_complete=on_complete)

    def close(self):
        self.outcomes.put(runtime.RuntimeClosed("runtime is closed"))
        super().close()


class NativeBackendRetryTests(unittest.TestCase):
    """A request whose engine fails before its first token is re-run once on
    the restarted engine. What a test reads is what the server shows: the
    client's events, the requests the engine is sent, and the request log
    (its Started, Retry and end lines)."""

    def setUp(self):
        patcher = mock.patch.object(backend_api, "print_status")
        patcher.start()
        self.addCleanup(patcher.stop)
        # A second relaunch in a row backs off; keep it short.
        backoff = mock.patch.object(supervision, "BACKOFF_BASE_SECONDS", 0.01)
        backoff.start()
        self.addCleanup(backoff.stop)
        self.native = RelaunchingRuntime()
        self.records = []
        self.transport = backend_api.NativeBackend(
            self.native, DigitTokenizer(), self.records.append
        )
        self.addCleanup(self.transport.close)

    @staticmethod
    def wait_until(predicate, timeout=2.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() >= deadline:
                raise AssertionError("test condition did not become true")
            time.sleep(0.001)

    @staticmethod
    def events_to_terminal(job):
        events = []
        while not events or events[-1][0] not in ("done", "error"):
            events.append(job.events.get(timeout=1))
        return events

    def fail_call(self, call, *, emitted=()):
        """Fail the engine under `call` after it emitted `emitted`, in the
        runtime's order: the listener, then the call's completion."""
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        for event in emitted:
            call.emit(event)
        self.native.fail()
        call.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))

    def wait_for_retry(self, call):
        """Wait for the Retry line that ends `call`, a run to be run again."""
        line = {"outcome": "retry", "request_id": call.request_id}
        self.wait_until(lambda: line in self.records)

    def failed_before_its_first_token(self, job):
        """Submit `job` and fail its engine before its first token; return
        the failed run once its Retry line is logged."""
        self.transport.submit(job)
        call = self.native.calls[-1]
        self.fail_call(call)
        self.wait_for_retry(call)
        return call

    def relaunch(self):
        self.native.outcomes.put(None)
        self.wait_until(lambda: self.transport.recovery is None)

    def assert_error(self, job, status, code):
        kind, error = self.events_to_terminal(job)[-1]
        self.assertEqual(kind, "error")
        self.assertEqual((error.status, error.code), (status, code))
        return error

    def test_request_without_output_is_rerun_once_and_completes(self):
        job = make_job()
        failed = self.failed_before_its_first_token(job)
        self.assertEqual(len(self.native.calls), 1)
        self.relaunch()
        # The restarted engine is sent the same request.
        self.assertEqual(len(self.native.calls), 2)
        first, second = self.native.requests
        self.assertEqual(second.frame, first.frame)
        call = self.native.calls[1]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        call.emit(wire.TokensEvent(call.request_id, 0, (7,)))
        call.complete(result=success_result(call, tokens=(7,)))
        events = self.events_to_terminal(job)
        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds.count("start"), 1)
        self.assertNotIn("error", kinds)
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(
            "".join(payload for kind, payload in events if kind == "text"), "7"
        )
        # The failed run's lines name the engine's id of it, the re-run's
        # its own.
        self.assertEqual(
            [(record["outcome"], record["request_id"]) for record in self.records],
            [
                ("started", failed.request_id),
                ("retry", failed.request_id),
                ("started", call.request_id),
                ("stop", call.request_id),
            ],
        )

    def test_reruns_are_fitted_to_a_relaunch_serving_less_context(self):
        """A relaunch whose plan holds less context serves less, and refuses a
        request past it: a request waiting for its re-run is fitted to it as
        a new one is, its output and its thinking's share of it to the room
        its prompt leaves, and one whose prompt no longer fits ends as a new
        one would, never sent."""
        generation = dataclasses.replace(
            make_job(101),
            chat_format=QWEN,
            thinking_token_budget=32,
            requested_max_new_tokens=37,
        )
        outgrown = dataclasses.replace(
            make_job(102), prompt_tokens=array.array("I", [11] * 20)
        )
        scoring = dataclasses.replace(
            make_job(103),
            prompt_tokens=array.array("I", [12] * 20),
            max_new_tokens=0,
            sampling=wire.SamplingParameters(),
            score_tokens=(5, 6),
        )
        for job in (generation, outgrown, scoring):
            self.transport.submit(job)
        failed = list(self.native.calls)
        self.native.fail()
        for call in failed:
            call.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))
            self.wait_for_retry(call)
        self.assertFalse(generation.output_clamped_to_context)
        self.native.capabilities = dataclasses.replace(READY, max_context_tokens=20)
        self.relaunch()
        first, _, scored = (request.frame for request in self.native.requests[:3])
        # The generation's 37 tokens of output, its whole limit, become the
        # 16 its 4-token prompt leaves, the context now ending it, and its
        # thinking takes a new request's share of them,
        # 32 * 16 // min(37, 32 + 16), not the 32 of 37; the scoring job's
        # prompt fills the context, which it may.
        self.assertEqual(first.thinking_budget.tokens, 32)
        self.assertEqual(
            [request.frame for request in self.native.requests[3:]],
            [
                dataclasses.replace(
                    first,
                    logical_max_output_tokens=16,
                    thinking_budget=dataclasses.replace(
                        first.thinking_budget, tokens=13
                    ),
                ),
                scored,
            ],
        )
        self.assertTrue(generation.output_clamped_to_context)
        error = self.assert_error(outgrown, 400, "context_length_exceeded")
        self.assertEqual(
            error.message,
            "prompt exceeds the context window: 20 tokens > 19 maximum input tokens",
        )
        self.assertEqual(
            (self.records[-1]["request_id"], self.records[-1]["error_code"]),
            (failed[1].request_id, "context_length_exceeded"),
        )

    def test_failed_runs_late_tokens_never_reach_the_client(self):
        # A failure found off the reader thread (a status timeout) can end the
        # run while the reader still delivers its last events: they reach the
        # client neither while the request waits for its re-run nor once the
        # re-run runs.
        job = make_job()
        failed = self.failed_before_its_first_token(job)
        failed.emit(wire.TokensEvent(failed.request_id, 0, (7,)))
        self.relaunch()
        failed.emit(wire.TokensEvent(failed.request_id, 1, (9,)))
        call = self.native.calls[1]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        call.emit(wire.TokensEvent(call.request_id, 0, (8,)))
        call.complete(result=success_result(call, tokens=(8,)))
        events = self.events_to_terminal(job)
        text = "".join(payload for kind, payload in events if kind == "text")
        self.assertEqual(text, "8")
        self.assertEqual(events[-1][0], "done")

    def test_tokens_taken_as_the_engine_fails_end_the_run_without_a_rerun(self):
        """The reader takes the run's first tokens just as a failure found off
        it (a status timeout) ends the run, and delivers them after: the run's
        output began, so it is answered, not re-run, and its client never gets
        its tokens followed by a re-run's."""
        job = make_job()
        self.transport.submit(job)
        call = self.native.calls[0]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        deliver = self.transport._on_event
        taken = threading.Event()
        delivered = threading.Event()
        # Whether the reader held the tokens until the run's end was logged.
        held = []

        def deliver_late(state, event):
            if isinstance(event, wire.TokensEvent):
                taken.set()
                held.append(delivered.wait(2))
            deliver(state, event)

        self.enterContext(
            mock.patch.object(self.transport, "_on_event", side_effect=deliver_late)
        )
        reader = threading.Thread(
            target=call.emit, args=(wire.TokensEvent(call.request_id, 0, (7,)),)
        )
        reader.start()
        self.assertTrue(taken.wait(2))
        self.native.fail()
        call.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))
        # The run's end is logged: its error, or its Retry line.
        self.wait_until(
            lambda: any(record["outcome"] != "started" for record in self.records)
        )
        delivered.set()
        reader.join(2)
        self.assertEqual((held, reader.is_alive()), ([True], False))
        self.relaunch()
        self.assertEqual(len(self.native.calls), 1)
        events = self.events_to_terminal(job)
        self.assertEqual([kind for kind, _ in events], ["start", "error"])
        self.assertEqual(events[-1][1].code, "runtime_unavailable")

    def submit_held(self, job, error=None):
        """Submit `job` on a thread of its own, whose first run's submit, once
        written, returns, or raises `error`, only when the returned event is
        set; the thread is returned too."""
        native_submit = self.native.submit
        written, release = threading.Event(), threading.Event()

        def held(request, **listeners):
            call = native_submit(request, **listeners)
            if len(self.native.calls) == 1:
                written.set()
                release.wait(2)
                if error is not None:
                    raise error
            return call

        self.enterContext(mock.patch.object(self.native, "submit", side_effect=held))
        submitter = threading.Thread(target=self.transport.submit, args=(job,))
        submitter.start()
        self.assertTrue(written.wait(2))
        return submitter, release

    def test_a_late_return_of_the_failed_runs_submit_keeps_the_reruns_call(self):
        """The failed run's submit returns only after the run failed, was
        parked and its re-run admitted: the request's call and engine id stay
        the re-run's, so a stop or a cancel reaches the run in flight."""
        job = make_job()
        submitter, release = self.submit_held(job)
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)
        self.relaunch()
        rerun = self.native.calls[1]
        release.set()
        submitter.join(2)
        self.assertFalse(submitter.is_alive())
        with self.transport.lock:
            state = self.transport.active[job.request_id]
            self.assertIs(state.call, rerun)
        self.assertEqual(job.engine_request_id, rerun.request_id)

    def test_a_late_return_while_the_run_waits_for_its_rerun_names_it(self):
        """The failed run's submit returns once the run is parked, before the
        relaunch, and its client then leaves: the request's line names the
        failed run, as its Started and Retry lines did."""
        job = make_job()
        submitter, release = self.submit_held(job)
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)
        release.set()
        submitter.join(2)
        self.assertFalse(submitter.is_alive())
        self.transport.cancel(job)
        self.assertEqual(
            [(record["outcome"], record.get("request_id")) for record in self.records],
            [
                ("started", failed.request_id),
                ("retry", failed.request_id),
                ("cancelled", failed.request_id),
            ],
        )

    def test_a_late_return_before_the_reruns_submit_raises_names_it(self):
        """The failed run's submit returns once its re-run was admitted, and
        the re-run's then raises: the re-run has no id of its own, and the
        request's line names the failed run, as its Started and Retry lines
        did."""
        job = make_job()
        submitter, release = self.submit_held(job)
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)

        def raised_after_the_late_return(request, **listeners):
            release.set()
            submitter.join(2)
            raise runtime.EngineUnhealthy("native protocol write failed: EPIPE")

        self.enterContext(
            mock.patch.object(
                self.native, "submit", side_effect=raised_after_the_late_return
            )
        )
        self.relaunch()
        self.assertFalse(submitter.is_alive())
        self.assert_error(job, 503, "runtime_unavailable")
        self.assertEqual(
            [(record["outcome"], record.get("request_id")) for record in self.records],
            [
                ("started", failed.request_id),
                ("retry", failed.request_id),
                ("error", failed.request_id),
            ],
        )

    def test_a_replacement_dead_at_ready_keeps_its_requests_parked(self):
        """The replacement engine exits just after Ready, before its failure
        reaches the backend: wait_ready says it no longer serves. Its
        requests stay parked, neither fitted to its context nor sent to it,
        and the relaunch the failure owes re-runs them."""
        job = make_job()
        self.transport.submit(job)
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)
        # The dead replacement planned less context than the request needs.
        self.native.capabilities = dataclasses.replace(READY, max_context_tokens=4)
        self.native.outcomes.put("dead")
        self.wait_until(lambda: self.transport.recovery is None)
        self.assertEqual(len(self.native.calls), 1)
        self.assertIn(job.request_id, self.transport.parked)
        self.assertTrue(
            job.events.empty()
            or all(kind not in ("error", "done") for kind, _ in list(job.events.queue))
        )
        # Its failure arrives and owes the next relaunch, which serves.
        self.native.capabilities = READY
        self.native.fail()
        self.relaunch()
        rerun = self.native.calls[1]
        rerun.emit(wire.StartEvent(rerun.request_id, 0, 0))
        rerun.emit(wire.TokensEvent(rerun.request_id, 0, (7,)))
        rerun.complete(result=success_result(rerun, tokens=(7,)))
        self.assertEqual(self.events_to_terminal(job)[-1][0], "done")

    def claim_lock_watch(self):
        """Wrap the backend's lock so the recovery worker's first acquisition
        after its replacement's Ready is told (the returned event) as it
        starts to wait: the test then acts while that acquisition is blocked.
        The returned callable is the Ready outcome that arms it."""
        lock, armed, acquiring = (
            self.transport.lock,
            threading.Event(),
            threading.Event(),
        )
        test_thread = threading.current_thread()

        class Watched:
            def acquire(self, *args, **kwargs):
                if armed.is_set() and threading.current_thread() is not test_thread:
                    acquiring.set()
                return lock.acquire(*args, **kwargs)

            def release(self):
                lock.release()

            __enter__ = acquire

            def __exit__(self, *_):
                lock.release()

        self.transport.lock = Watched()
        return lock, armed.set, acquiring

    def test_a_replacement_dying_while_the_relaunch_waits_keeps_its_requests(self):
        """The replacement is Ready, then dies while the relaunch waits for
        the backend lock, its failure not yet reported: readiness read before
        the lock is stale. Its requests stay parked, neither fitted to its
        context nor sent to it."""
        job = make_job()
        self.transport.submit(job)
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)
        self.native.capabilities = dataclasses.replace(READY, max_context_tokens=4)
        lock, arm, acquiring = self.claim_lock_watch()
        with lock:
            self.native.outcomes.put(arm)
            self.assertTrue(acquiring.wait(2))
            # The engine exits while the relaunch waits for the lock.
            self.native.ready = False
        self.wait_until(lambda: self.transport.recovery is None)
        self.assertEqual(len(self.native.calls), 1)
        self.assertIn(job.request_id, self.transport.parked)

    def test_a_replacement_fenced_between_its_check_and_its_claim_is_not_trusted(self):
        """The runtime fences the replacement (its state lock, as a failure
        does) just after the relaunch reads it ready, before it fits the
        parked requests: the check and the fit hold that lock together, so the
        fence waits, and every fit decision is made on an engine not fenced."""
        job = make_job()
        self.transport.submit(job)
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)
        native, fenced, blocked = self.native, threading.Event(), threading.Event()
        decided_fenced = []

        def fence():
            if not native.state_lock.acquire(blocking=False):
                blocked.set()
                native.state_lock.acquire()
            try:
                native.ready = False
                fenced.set()
            finally:
                native.state_lock.release()

        fit = backend_api._fit_to_context

        def fit_fenced_meanwhile(job, context):
            if not decided_fenced:
                threading.Thread(target=fence, daemon=True).start()
                self.assertTrue(
                    any(
                        event.wait(0.001)
                        for _ in range(2000)
                        for event in (fenced, blocked)
                    )
                )
            decided_fenced.append(fenced.is_set())
            return fit(job, context)

        with mock.patch.object(
            backend_api, "_fit_to_context", side_effect=fit_fenced_meanwhile
        ):
            self.relaunch()
        self.assertTrue(fenced.wait(2))
        self.assertEqual(decided_fenced, [False])

    def test_an_unfit_rerun_whose_failed_submit_has_not_returned_names_it(self):
        """The run fails before its start while its submit has not returned,
        and the relaunch serves too little context for its re-run: the
        request's error line names the failed run, as its Retry line did."""
        job = make_job()
        submitter, release = self.submit_held(job)
        failed = self.native.calls[0]
        self.native.fail()
        failed.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))
        self.wait_for_retry(failed)
        self.native.capabilities = dataclasses.replace(READY, max_context_tokens=4)
        self.relaunch()
        release.set()
        submitter.join(2)
        self.assertFalse(submitter.is_alive())
        self.assert_error(job, 400, "context_length_exceeded")
        self.assertEqual(
            [(record["outcome"], record.get("request_id")) for record in self.records],
            [("retry", failed.request_id), ("error", failed.request_id)],
        )

    def test_a_late_raise_of_the_failed_runs_submit_leaves_the_rerun(self):
        """The failed run's submit raises, its write having met the engine
        gone, only once its re-run was admitted: the re-run runs on and
        answers the request."""
        job = make_job()
        submitter, release = self.submit_held(
            job, runtime.EngineUnhealthy("native protocol write failed: EPIPE")
        )
        failed = self.native.calls[0]
        self.fail_call(failed)
        self.wait_for_retry(failed)
        self.relaunch()
        rerun = self.native.calls[1]
        release.set()
        submitter.join(2)
        self.assertFalse(submitter.is_alive())
        rerun.emit(wire.StartEvent(rerun.request_id, 0, 0))
        rerun.emit(wire.TokensEvent(rerun.request_id, 0, (7,)))
        rerun.complete(result=success_result(rerun, tokens=(7,)))
        events = self.events_to_terminal(job)
        self.assertEqual([kind for kind, _ in events], ["start", "text", "done"])

    def test_a_failed_runs_progress_is_published_before_it_is_parked(self):
        """The reader takes the failed run's prompt progress just as the run
        fails: its publication and the run's parking are one under the lock,
        so the progress is published before the run is parked, never after
        its Retry line."""
        job = make_job()
        self.transport.submit(job)
        call = self.native.calls[0]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        deliver = self.transport._on_event
        taken = threading.Event()
        retry = {"outcome": "retry", "request_id": call.request_id}
        # Whether the run's Retry line was logged before its progress was
        # published.
        retried_first = []

        def deliver_late(state, event):
            if isinstance(event, wire.PromptProgressEvent):
                taken.set()
                # Were the progress published outside the lock that parks the
                # run, the run would be parked within milliseconds.
                deadline = time.monotonic() + 0.05
                while retry not in self.records and time.monotonic() < deadline:
                    time.sleep(0.001)
                retried_first.append(retry in self.records)
            deliver(state, event)

        self.enterContext(
            mock.patch.object(self.transport, "_on_event", side_effect=deliver_late)
        )
        reader = threading.Thread(
            target=call.emit,
            args=(
                wire.PromptProgressEvent(call.request_id, 2, len(job.prompt_tokens)),
            ),
        )
        reader.start()
        self.assertTrue(taken.wait(2))
        self.native.fail()
        call.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))
        self.wait_for_retry(call)
        reader.join(2)
        self.assertEqual(retried_first, [False])

    def test_request_with_output_is_not_rerun(self):
        job = make_job()
        self.transport.submit(job)
        call = self.native.calls[0]
        self.fail_call(call, emitted=[wire.TokensEvent(call.request_id, 0, (7,))])
        self.assert_error(job, 503, "runtime_unavailable")
        self.relaunch()
        self.assertEqual(len(self.native.calls), 1)

    def test_an_image_request_is_rerun_with_what_gives_its_pixels(self):
        # A request holds its images' sources until it ends, so the
        # restarted engine asks for their pixels as the failed one did.
        job = make_job()
        job.image_spans = (wire.ImageSpan(0, 1, 2, 2, 1, 2),)
        job.pixel_provider = lambda _span: bytes(job.image_spans[0].pixel_bytes)
        self.failed_before_its_first_token(job)
        self.relaunch()
        self.assertEqual(len(self.native.calls), 2)
        first, second = self.native.requests
        self.assertEqual(second.frame, first.frame)
        self.assertIs(second.pixel_provider, first.pixel_provider)
        call = self.native.calls[1]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        call.emit(wire.TokensEvent(call.request_id, 0, (7,)))
        call.complete(result=success_result(call, tokens=(7,)))
        self.assertEqual(self.events_to_terminal(job)[-1][0], "done")
        self.assertIsNone(job.pixel_provider)

    def test_rerun_that_fails_again_is_not_rerun_twice(self):
        job = make_job()
        self.failed_before_its_first_token(job)
        self.relaunch()
        self.fail_call(self.native.calls[1])
        self.assert_error(job, 503, "runtime_unavailable")
        self.relaunch()
        self.assertEqual(len(self.native.calls), 2)

    def test_only_the_runs_clients_send_count_toward_the_failures_in_a_row(self):
        """A request whose every run fails the engine stops the relaunches at
        the CRASH_LOOP_FAILURES-th run its client sends, as it would were it
        never re-run: a failure while the engine ran only re-runs counts
        toward no crash loop."""
        for _ in range(supervision.CRASH_LOOP_FAILURES - 1):
            job = make_job()
            self.failed_before_its_first_token(job)
            self.relaunch()
            self.fail_call(self.native.calls[-1])
            self.assert_error(job, 503, "runtime_unavailable")
            self.relaunch()
        job = make_job()
        self.transport.submit(job)
        self.fail_call(self.native.calls[-1])
        self.assert_error(job, 500, "engine_failed")
        self.assertEqual(
            len(self.native.calls), 2 * supervision.CRASH_LOOP_FAILURES - 1
        )

    def test_a_failure_while_the_engine_ran_only_reruns_relaunches_at_once(self):
        """A second failure in a row is relaunched after the backoff, and its
        clients are asked to retry after it; one while the engine ran only
        re-runs counts toward no failures in a row, and the relaunch after
        it is due at once."""
        self.enterContext(mock.patch.object(supervision, "BACKOFF_BASE_SECONDS", 5.0))
        job = make_job()
        self.failed_before_its_first_token(job)
        self.relaunch()
        self.fail_call(self.native.calls[1])
        self.assertEqual(
            self.assert_error(job, 503, "runtime_unavailable").retry_after, 1
        )
        self.relaunch()
        job = make_job()
        self.transport.submit(job)
        call = self.native.calls[2]
        self.fail_call(call, emitted=[wire.TokensEvent(call.request_id, 0, (7,))])
        # The relaunch after this, the second failure in a row, is due in 5 s.
        self.assertGreater(
            self.assert_error(job, 503, "runtime_unavailable").retry_after, 1
        )

    def test_restarts_that_stop_end_a_request_waiting_for_its_rerun(self):
        """A failure with no request in service counts toward the failures in
        a row, as does one while a request only waits for its re-run: the one
        that stops the relaunches ends that request with 500 engine_failed,
        its line naming its failed run."""
        for _ in range(supervision.CRASH_LOOP_FAILURES - 2):
            self.native.fail()
            self.relaunch()
        job = make_job()
        failed = self.failed_before_its_first_token(job)
        self.native.fail()
        self.assert_error(job, 500, "engine_failed")
        self.assertEqual(
            (self.records[-1]["request_id"], self.records[-1]["error_code"]),
            (failed.request_id, "engine_failed"),
        )

    def test_rerun_progress_never_regresses(self):
        job = make_job()
        self.transport.submit(job)
        call = self.native.calls[0]
        self.fail_call(call, emitted=[wire.PromptProgressEvent(call.request_id, 3, 10)])
        self.wait_for_retry(call)
        self.relaunch()
        call = self.native.calls[1]
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        for processed in (2, 3, 4):
            call.emit(wire.PromptProgressEvent(call.request_id, processed, 10))
        call.complete(result=success_result(call))
        progress = [
            payload["processed"]
            for kind, payload in self.events_to_terminal(job)
            if kind == "progress"
        ]
        self.assertEqual(progress, [3, 4])

    def test_rerun_refused_at_admission_gets_the_submit_refusal(self):
        # The restarted engine failed again between Ready and the re-run's
        # write.
        job = make_job()
        failed = self.failed_before_its_first_token(job)
        self.native.mode = "raise_before_call"
        self.relaunch()
        self.assert_error(job, 503, "engine_recovering")
        self.assertEqual(self.native.submit_attempts, 2)
        # The request was admitted once: the re-run's refusal is logged, the
        # end of the failed run its Retry line named.
        self.assertEqual(
            (self.records[-1].get("request_id"), self.records[-1]["error_code"]),
            (failed.request_id, "engine_recovering"),
        )

    def test_a_request_waiting_for_its_rerun_ends_as_the_server_closes(self):
        job = make_job()
        self.failed_before_its_first_token(job)
        self.transport.close()
        self.assert_error(job, 503, "server_shutdown")
        self.assertEqual(len(self.native.calls), 1)

    def test_a_request_cancelled_while_it_waits_for_its_rerun_ends_cancelled(self):
        """Its client left: it ends as a cancelled run does, no output, its
        line under its failed run's id, and is not re-run."""
        job = make_job()
        failed = self.failed_before_its_first_token(job)
        self.transport.cancel(job)
        kind, result = self.events_to_terminal(job)[-1]
        self.assertEqual(kind, "done")
        self.assertEqual((result.reason, result.completion_tokens), ("cancelled", 0))
        self.assertEqual(
            (self.records[-1]["outcome"], self.records[-1].get("request_id")),
            ("cancelled", failed.request_id),
        )
        self.relaunch()
        self.assertEqual(len(self.native.calls), 1)

    def test_a_drain_ends_a_request_waiting_for_its_rerun_at_once(self):
        job = make_job()
        self.failed_before_its_first_token(job)
        self.assertEqual(self.transport.drain(2.0), 0)
        self.assert_error(job, 503, "server_shutdown")
        self.relaunch()
        self.assertEqual(len(self.native.calls), 1)

    def test_a_failure_during_a_drain_reruns_nothing(self):
        job = make_job()
        self.transport.submit(job)
        call = self.native.calls[0]
        # Started, so the drain lets it run.
        call.emit(wire.StartEvent(call.request_id, 0, 0))
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            draining = pool.submit(self.transport.drain, 2.0)
            self.wait_until(lambda: self.transport.refusal() is not None)
            self.native.fail()
            call.complete(error=runtime.EngineUnhealthy("native protocol reached EOF"))
            self.assertEqual(draining.result(timeout=3), 0)
        self.assert_error(job, 503, "runtime_unavailable")

    def test_a_drain_as_the_relaunch_serves_refuses_the_rerun(self):
        # The relaunch tells its follower that the engine serves once it has
        # taken the request for its re-run: a drain begun then refuses the
        # re-run, which leaves nothing running, and ends the failed run's
        # line.
        job = make_job()
        failed = self.failed_before_its_first_token(job)
        self.transport.follow(lambda recovering: recovering or self.transport.drain(0))
        self.relaunch()
        self.assert_error(job, 503, "server_shutdown")
        self.assertEqual(len(self.native.calls), 1)
        self.assertEqual(self.transport.drain(0), 0)
        self.assertEqual(
            (self.records[-1].get("request_id"), self.records[-1]["error_code"]),
            (failed.request_id, "server_shutdown"),
        )

    def test_drain_ends_a_rerun_its_restarted_engine_has_not_started(self):
        job = make_job()
        self.failed_before_its_first_token(job)
        self.relaunch()
        call = self.native.calls[1]
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            draining = pool.submit(self.transport.drain, 2.0)
            self.wait_until(lambda: call.end_requested)
            call.complete(
                result=success_result(call, reason=wire.FinishReason.CANCELLED)
            )
            self.assertEqual(draining.result(timeout=3), 0)
        self.assert_error(job, 503, "server_shutdown")


class ByteLevelTestTokenizer:
    def __init__(self, raw_tokens):
        alphabet = byte_alphabet()
        vocabulary = {"[UNK]": 0, "<eos>": 1}
        self.token_ids = []
        for raw in raw_tokens:
            token = "".join(alphabet[value] for value in raw)
            token_id = vocabulary.setdefault(token, len(vocabulary))
            self.token_ids.append(token_id)
        self.backend_tokenizer = Tokenizer(
            models.WordLevel(vocabulary, unk_token="[UNK]")
        )
        self.backend_tokenizer.add_special_tokens(["<eos>"])
        self.backend_tokenizer.decoder = decoders.ByteLevel()
        self.eos_token_id = vocabulary["<eos>"]

    def decode(self, token_ids, skip_special_tokens=True, **_kwargs):
        return self.backend_tokenizer.decode(
            token_ids, skip_special_tokens=skip_special_tokens
        )


class CallbackStreamerTests(unittest.TestCase):
    def test_callback_streamer_emits_no_space_text_before_end(self):
        for raw_tokens in (
            [b"abcdefghijklmnop", b"qrst", b"uv", b"wx"],
            [b'{"', b"abcdefgh", b"ij", b'":', b"1234", b"567890", b"}"],
        ):
            tokenizer = ByteLevelTestTokenizer(raw_tokens)
            chunks = []
            streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
            for token_id in tokenizer.token_ids:
                streamer.put_tokens([token_id])
            expected = tokenizer.decode(tokenizer.token_ids)
            self.assertGreater(len(chunks), 1)
            self.assertEqual("".join(chunks), expected)
            before_end = list(chunks)
            streamer.end()
            self.assertEqual(chunks, before_end)

    def test_reasoning_tokens_end_where_the_splitter_ends_reasoning(self):
        # A call-open token ends the reasoning where a call may follow and its
        # text opens one; a </think> ends it always. An output that meets
        # neither ends inside its reasoning (reasoning_open); one cut inside a
        # call that opened there does not.
        think_end = QWEN.think_end_id
        call = QWEN.call_open_id
        texts = {
            1: "a",
            2: " b",
            3: "\n<function=",
            call: "<tool_call>",
            think_end: "</think>",
        }
        tokenizer = TextTokenizer(texts)
        for token_ids, tool_calls, expected, inside in (
            ([1, 2, think_end, 1], False, 2, False),
            ([1, call, 3, think_end], False, 3, False),
            ([1, call, 3, think_end], True, 1, False),
            ([1, call, 2, think_end], True, 3, False),
            ([1, call, 3], True, 1, False),
            ([1, call, 3], False, 3, True),
            ([1, 2], True, 2, True),
        ):
            with self.subTest(token_ids=token_ids, tool_calls=tool_calls):
                streamer = streamed(tokenizer, token_ids)
                self.assertEqual(
                    streamer.count_reasoning_tokens(QWEN, True, tool_calls), expected
                )
                self.assertEqual(
                    streamer.reasoning_open(QWEN, True, tool_calls), inside
                )
                self.assertEqual(streamer.count_reasoning_tokens(QWEN, False, True), 0)
                self.assertFalse(streamer.reasoning_open(QWEN, False, True))

    def test_reasoning_tokens_count_what_the_splitter_reads(self):
        """The tokens count_reasoning_tokens counts decode to exactly the
        reasoning ReasoningSplitter reads from the output's text, over random
        outputs of THINK_START, THINK_END, a call's opening in one or two
        tokens after TOOL_CALL_OPEN, a stray TOOL_CALL_OPEN no call follows,
        and text: the server's two copies of where reasoning ends agree."""
        # Qwen's generation prompt opens the reasoning, and its THINK_START
        # is a token as any other; Flint's model opens it itself.
        for chat_format, think_start in (
            (QWEN, 248_068),
            (FLINT, FLINT.think_start_ids[0]),
        ):
            texts = {
                1: "a",
                2: " b",
                3: "\n",
                4: "<function=",
                5: "\n<function=",
                6: "f>\n",
                think_start: THINK_START,
                chat_format.think_end_id: THINK_END,
                chat_format.call_open_id: TOOL_CALL_OPEN,
            }
            tokenizer = TextTokenizer(texts)
            vocabulary = sorted(texts)
            randomizer = random.Random(1175)
            for _ in range(400):
                token_ids = randomizer.choices(vocabulary, k=randomizer.randint(0, 10))
                streamer = streamed(tokenizer, token_ids)
                for thinking, tool_calls in itertools.product((False, True), repeat=2):
                    counted = streamer.count_reasoning_tokens(
                        chat_format, thinking, tool_calls
                    )
                    # The model's own THINK_START opens the reasoning and is
                    # not part of it.
                    start = int(
                        not thinking
                        and bool(chat_format.think_start_ids)
                        and token_ids[:1] == list(chat_format.think_start_ids)
                    )
                    splitter = ReasoningSplitter(thinking, tool_calls, chat_format)
                    parts = [
                        part
                        for token in token_ids
                        for part in splitter.put(texts[token])
                    ] + splitter.finish()
                    with self.subTest(
                        chat_format=chat_format.message_boundary,
                        token_ids=token_ids,
                        thinking=thinking,
                        tool_calls=tool_calls,
                    ):
                        self.assertEqual(
                            tokenizer.decode(token_ids[start : start + counted]),
                            "".join(
                                text
                                for kind, text in parts
                                if kind == "reasoning_content"
                            ),
                        )

    def test_reasoning_tokens_go_on_after_a_call_in_the_reasoning(self):
        """The tokens of the reasoning the splitter and the projector read,
        where the model calls tools in a think block it has not closed: over
        random outputs of text, calls, with and without their TOOL_CALL_CLOSE
        and with one in a value, openings that name no function, stray
        TOOL_CALL_OPENs and THINK_ENDs, each token of text one character.
        Whitespace around calls is no reasoning, and an output that ends with
        a call does not end inside it."""
        think_end, call, close = QWEN.think_end_id, QWEN.call_open_id, 5
        texts = {
            1: "a",
            2: "b",
            3: "\n",
            4: "\n<function=f>\n</function>",
            6: "\n<function=f>\n<parameter=x>\n",
            7: "\n</parameter>\n</function>",
            8: "\n<function=a\nb>",
            9: "\n<function=f\n<parameter=x>",
            close: TOOL_CALL_CLOSE,
            call: TOOL_CALL_OPEN,
            think_end: THINK_END,
        }
        tokenizer = TextTokenizer(texts)
        whole, held = [call, 4, close], [call, 6, 1, close, 7, close]

        def count(token_ids):
            streamer = streamed(tokenizer, token_ids, QWEN.tags)
            return (
                streamer.count_reasoning_tokens(QWEN, True, True),
                streamer.reasoning_open(QWEN, True, True),
            )

        for token_ids, expected in (
            ([1, *whole, 2, 1, think_end, 1], (3, False)),
            ([1, *whole, 3, *whole, 3, think_end, 1], (1, False)),
            ([1, *whole, 3, 2], (3, True)),
            ([1, *whole], (1, False)),
            ([1, *whole, 3], (1, False)),
            ([1, *whole, 2, call, 4], (2, False)),
            ([*whole, 2, think_end], (1, False)),
            ([1, think_end, *whole, 2], (1, False)),
            ([1, *held, 2, 1], (3, True)),
            ([1, call, 4, 2, 1, think_end, 1], (3, False)),
            ([1, call, 4, *whole, 2], (2, True)),
            ([1, call, 4, think_end, 2], (1, False)),
            ([call, 8, 1, close, 2], (0, False)),
            ([1, *whole, 2, call, 9, 1, close, 2], (2, False)),
        ):
            with self.subTest(token_ids=token_ids):
                self.assertEqual(count(token_ids), expected)

        randomizer = random.Random(1300)
        units = [[1], [2], [call], [think_end], whole, whole, held, [call, 4]]
        units += [[call, 8], [call, 9, 1, close]]
        policy = ToolPolicy(
            schemas={"f": {"type": "object"}},
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
        )
        for _ in range(600):
            token_ids = [
                token
                for unit in randomizer.choices(units, k=randomizer.randint(0, 8))
                for token in unit
            ]
            splitter = ReasoningSplitter(True, True, QWEN)
            projector = StreamingToolCallProjector(policy, "x", syntax=QWEN_XML)
            reasoning = []
            for field, text in [
                *itertools.chain.from_iterable(
                    self.read(splitter, projector, texts[token]) for token in token_ids
                ),
                *splitter.finish(),
                *projector.finish(False)[2],
            ]:
                if field == "reasoning_content":
                    reasoning.append(text)
            with self.subTest(token_ids=token_ids):
                self.assertEqual(
                    count(token_ids)[0],
                    len("".join(reasoning).replace(TOOL_CALL_OPEN, "x")),
                )

    def test_reasoning_tokens_read_a_tag_spelled_after_a_call_as_text(self):
        """After a call in the reasoning, a </think> or a </tool_call> the
        model spelled with tokens other than the tag's own is text to the
        splitter and the projector, which read what the stream sent, marked
        (TagMarker): the reasoning goes on past it to the model's own close,
        and its count reads the same text."""
        think_end, call, close = QWEN.think_end_id, QWEN.call_open_id, 5
        texts = {
            1: "a",
            2: "b",
            4: "\n<function=f>\n</function>",
            10: " strip the </think> tag",
            11: "</",
            12: "tool_call>",
            close: TOOL_CALL_CLOSE,
            call: TOOL_CALL_OPEN,
            think_end: THINK_END,
        }
        tokenizer = TextTokenizer(texts)
        policy = ToolPolicy(
            schemas={"f": {"type": "object"}},
            required=False,
            parallel=True,
            strict=frozenset(),
            constrained=False,
        )
        for token_ids, reasoning, expected in (
            ([1, call, 4, 10, 2, think_end, 1], "a strip the </think> tagb", 3),
            ([1, call, 4, 11, 12, 2, think_end, 1], "a</tool_call>b", 4),
        ):
            with self.subTest(token_ids=token_ids):
                splitter = ReasoningSplitter(True, True, QWEN)
                projector = StreamingToolCallProjector(policy, "x", syntax=QWEN_XML)
                read = []
                streamer = backend_api.CallbackStreamer(
                    tokenizer,
                    lambda text: read.extend(self.read(splitter, projector, text)),
                    tags=QWEN.tags,
                )
                streamer.put_tokens(token_ids)
                streamer.end()
                read += [*splitter.finish(), *projector.finish(False)[2]]
                self.assertEqual(
                    unmark(
                        "".join(
                            text for kind, text in read if kind == "reasoning_content"
                        )
                    ),
                    reasoning,
                )
                self.assertEqual(
                    (
                        streamer.count_reasoning_tokens(QWEN, True, True),
                        streamer.reasoning_open(QWEN, True, True),
                    ),
                    (expected, False),
                )

    @staticmethod
    def read(splitter, projector, text):
        for field, piece in splitter.put(text):
            if field == "content":
                yield from projector.put(piece, splitter.interrupted)
            else:
                yield field, piece

    def test_a_stray_call_open_ends_the_engine_count_not_the_reasoning(self):
        """Where a call may follow, the engine's thinking ends at the first
        call-open token (ThinkingBudget.also_ends: it sees one token at a
        time, and a longer end would change its cutoff kernel), the
        reasoning only at one a call's opening follows. A stray TOOL_CALL_OPEN
        ends the engine's count but not the reasoning, which can then run
        past the budget, as docs/server.md says: a change to either side
        fails here."""
        transport = backend_api.NativeBackend(
            DrivenRuntime(), DigitTokenizer(), lambda _record: None
        )
        self.addCleanup(transport.close)
        job = make_job()
        job.chat_format = QWEN
        job.thinking_token_budget = 8
        job.tool_policy = SimpleNamespace(schemas=("weather",))
        budget = transport._thinking_budget(job)
        texts = {
            1: "a",
            2: " b",
            QWEN.call_open_id: TOOL_CALL_OPEN,
            QWEN.think_end_id: THINK_END,
        }
        token_ids = [1, QWEN.call_open_id, 2, QWEN.think_end_id, 1]
        engine = next(
            index
            for index, token in enumerate(token_ids)
            if token in (budget.end[-1], budget.also_ends)
        )
        streamer = streamed(TextTokenizer(texts), token_ids)
        splitter = ReasoningSplitter(True, True, QWEN)
        parts = [part for token in token_ids for part in splitter.put(texts[token])]
        self.assertEqual(
            (
                engine,
                streamer.count_reasoning_tokens(QWEN, True, True),
                "".join(text for kind, text in parts if kind == "reasoning_content"),
            ),
            (1, 3, "a<tool_call> b"),
        )

    def test_callback_streamer_matches_one_shot_for_random_token_batches(self):
        family = "👨‍👩‍👧‍👦".encode()
        cases = (
            [bytes([value]) for value in family],
            [
                b"e",
                b"\xcc",
                b"\x81",
                b" + ",
                *[bytes([value]) for value in "中文".encode()],
            ],
            [b"prefix", b" ", b"suffix"],
            [b"\xf0", b"\x9f"],
        )
        for case_index, raw_tokens in enumerate(cases):
            tokenizer = ByteLevelTestTokenizer(raw_tokens)
            token_ids = list(tokenizer.token_ids)
            token_ids.insert(max(1, len(token_ids) // 2), tokenizer.eos_token_id)
            # The one-shot decode, less a character the output ends inside.
            expected = tokenizer.decode(token_ids).rstrip("\ufffd")
            for seed in range(50):
                randomizer = random.Random(seed)
                chunks = []
                streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
                offset = 0
                while offset < len(token_ids):
                    size = randomizer.randint(1, min(7, len(token_ids) - offset))
                    streamer.put_tokens(token_ids[offset : offset + size])
                    offset += size
                streamer.end()
                self.assertEqual("".join(chunks), expected, (raw_tokens, seed))
                if case_index == 0:
                    self.assertNotIn("�", "".join(chunks))

        tokenizer = ByteLevelTestTokenizer([bytes([value]) for value in range(256)])
        for seed in range(100):
            randomizer = random.Random(seed)
            token_ids = [
                tokenizer.token_ids[randomizer.randrange(256)]
                for _ in range(randomizer.randint(1, 128))
            ]
            for _ in range(randomizer.randrange(4)):
                token_ids.insert(
                    randomizer.randrange(len(token_ids) + 1), tokenizer.eos_token_id
                )
            chunks = []
            streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
            offset = 0
            while offset < len(token_ids):
                size = randomizer.randint(1, min(11, len(token_ids) - offset))
                streamer.put_tokens(token_ids[offset : offset + size])
                offset += size
            streamer.end()
            self.assertEqual(
                "".join(chunks), tokenizer.decode(token_ids).rstrip("\ufffd"), seed
            )

    def test_callback_streamer_drops_a_character_the_output_ends_inside(self):
        # "é" is b"\xc3\xa9". Output that ends after its first byte decodes it
        # to U+FFFD, which is dropped; one that text follows stays.
        tokenizer = ByteLevelTestTokenizer([b"caf", b"\xc3", b" noir"])
        caf, lead, noir = tokenizer.token_ids
        for incremental in (True, False):
            for token_ids, expected in (
                ([caf, lead], "caf"),
                ([caf, lead, noir, lead], "caf\ufffd noir"),
            ):
                chunks = []
                streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
                if not incremental:
                    # As an invalid DecodeStream prefix leaves it: the end
                    # decodes the whole output.
                    streamer.decode_stream = None
                streamer.put_tokens(token_ids)
                streamer.end()
                self.assertEqual("".join(chunks), expected)

    def test_callback_streamer_reconciles_an_invalid_decoder_prefix(self):
        tokenizer = ByteLevelTestTokenizer([b'{"', b"value", b'":', b"123", b"}"])
        chunks = []
        streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
        streamer.decode_stream = SimpleNamespace(
            step=mock.Mock(side_effect=ValueError("Invalid prefix encountered"))
        )
        streamer.put_tokens(tokenizer.token_ids)
        self.assertEqual(chunks, [])
        streamer.end()
        self.assertEqual("".join(chunks), tokenizer.decode(tokenizer.token_ids))

    def test_callback_streamer_stops_across_token_boundaries(self):
        tokenizer = ByteLevelTestTokenizer([b"alpha <ST", b"OP>hidden", b" trailing"])
        chunks = []
        stopped = []
        streamer = backend_api.CallbackStreamer(
            tokenizer,
            chunks.append,
            ("<STOP>", "unused"),
            lambda: stopped.append(True),
        )
        streamer.put_tokens(tokenizer.token_ids)
        streamer.end()
        self.assertEqual("".join(chunks), "alpha ")
        self.assertEqual(stopped, [True])
        self.assertEqual(streamer.stop_sequence, "<STOP>")

        # Stops that overlap themselves and each other: the output ends where
        # the earliest-starting stop begins, though a stop listed before it
        # completes on the same token.
        tokenizer = ByteLevelTestTokenizer([b"a", b"a", b"ab"])
        chunks = []
        streamer = backend_api.CallbackStreamer(tokenizer, chunks.append, ("ab", "aab"))
        for token in tokenizer.token_ids:
            streamer.put_tokens([token])
        streamer.end()
        self.assertEqual(("".join(chunks), streamer.stop_sequence), ("a", "aab"))

    def test_callback_streamer_holds_two_long_stops_in_linear_time(self):
        # The output runs deep into one stop as long as a request may carry
        # while the other's every length is checked again: a rescan of every
        # length on every token takes tens of seconds here.
        length = MAX_STOP_CHARACTERS
        tokenizer = ByteLevelTestTokenizer([b"a", b"Z"])
        a, z = tokenizer.token_ids
        chunks = []
        streamer = backend_api.CallbackStreamer(
            tokenizer, chunks.append, ("a" * length + "X", "b" * length + "Y")
        )
        started = time.monotonic()
        for _ in range(length):
            streamer.put_tokens([a])
        self.assertEqual(chunks, [])
        streamer.put_tokens([z])
        streamer.end()
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual("".join(chunks), "a" * length + "Z")
        self.assertIsNone(streamer.stop_sequence)


if __name__ == "__main__":
    unittest.main()
