import dataclasses
import errno
import gc
import math
import os
import select
import signal
import struct
import subprocess
import sys
import threading
import time
import typing
import unittest
import weakref
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from dev.tests import native_peer
from dev.tests.server_fixtures import (
    READY,
    FakeFactory,
    FakeProcess,
    request,
    send_success,
    starts_read_late,
    thread_start_refused,
    wait_until,
)
from server import crash_trace, supervision
from server import protocol as wire
from server import runtime as engine_runtime


def f32_sampling(sampling):
    """The sampling a request frame carries: its float fields as f32."""
    hints = typing.get_type_hints(wire.SamplingParameters)
    return dataclasses.replace(
        sampling,
        **{
            field.name: struct.unpack(
                "<f", struct.pack("<f", getattr(sampling, field.name))
            )[0]
            for field in dataclasses.fields(wire.SamplingParameters)
            if hints[field.name] is float
        },
    )


READY_STATUS = b'{"schema_version":%d,"ready":true}' % wire.STATUS_SCHEMA_VERSION
# The source of the Ready an engine program of a test's own sends (w:
# server.protocol).
READY_SOURCE = "w.ReadyEvent(4, 131072, False, 248320, 9, (248046,))"


def answer_status(process, message):
    process.send(wire.StatusJsonEvent(message.correlation_id, READY_STATUS))


def thresholds(**changes):
    """The server's thresholds with `changes`, for a runtime built while they
    are patched in (supervision.THRESHOLDS)."""
    return mock.patch.object(
        supervision,
        "THRESHOLDS",
        dataclasses.replace(supervision.THRESHOLDS, **changes),
    )


def fast_liveness_probe(test):
    """Probes the loop every 50 ms and fails it after 200 ms without an answer."""
    test = thresholds(status_answer=0.2)(test)
    return mock.patch.object(supervision, "LIVENESS_INTERVAL_SECONDS", 0.05)(test)


class StuckEngine(FakeProcess):
    """An engine that ignores SIGTERM and exits `exit_after` seconds after
    SIGKILL (None: only once released). Its wait() blocks as Popen's does,
    until it exits or the timeout passes."""

    def __init__(self, exit_after=None, order=None):
        super().__init__()
        self.exit_after = exit_after
        self.order = order
        self.exits_at = None
        self.exiting = False

    def terminate(self):
        pass

    def kill(self):
        with self._condition:
            if self.exits_at is None and self.exit_after is not None:
                self.exits_at = time.monotonic() + self.exit_after

    def release(self):
        with self._condition:
            self.exits_at = time.monotonic()

    def poll(self):
        self._exit_if_due()
        return super().poll()

    def wait(self, timeout=None):
        end = None if timeout is None else time.monotonic() + timeout
        while not self._exit_if_due():
            if end is not None and time.monotonic() >= end:
                raise subprocess.TimeoutExpired("stuck-native", timeout)
            time.sleep(0.002)
        return super().wait()

    def _exit_if_due(self):
        with self._condition:
            if self._exit_code is not None:
                return True
            due = self.exits_at is not None and time.monotonic() >= self.exits_at
            first = due and not self.exiting
            self.exiting = self.exiting or due
        if first:
            if self.order is not None:
                self.order.append("old exited")
            self._exit(0)
        return due


def engine_factory(first, order=None):
    """A process factory: the first call hands out `first`, each later call a
    fresh ready engine. `made` lists every process handed out."""
    made = []

    def factory():
        if made and order is not None:
            order.append("spawn")  # a relaunch, never the first engine
        process = FakeProcess() if made else first
        made.append(process)
        return process

    factory.made = made
    return factory


class StallingPipe:
    """The write end of an OS pipe, as an engine's stdin: the first write
    that finds the pipe full sets `stalled` and holds its writer there,
    within the write, until `release` is set (5 s at most), so that a test
    sees the writer hold its write lock as long as it needs."""

    def __init__(self, fd):
        self._file = os.fdopen(fd, "wb", buffering=0)
        self.stalled = threading.Event()
        self.release = threading.Event()

    def fileno(self):
        return self._file.fileno()

    def write(self, data):
        written = self._file.write(data)
        if written is None and not self.stalled.is_set():
            self.stalled.set()
            self.release.wait(5)
        return written

    def close(self):
        self._file.close()


class RuntimeTests(unittest.TestCase):
    def test_the_engine_is_told_to_stop_on_the_servers_signal_alone(self):
        # A stop sent to the process group reaches the engine too: told so,
        # it waits for the server's own SIGTERM, which follows the drain.
        with mock.patch.object(engine_runtime.subprocess, "Popen") as popen:
            engine_runtime.MultiplexedRuntime._spawn(["splash", "serve-native"])
        environment = popen.call_args.kwargs["env"]
        self.assertEqual(environment["SPLASH_ENGINE_STOPPED_BY_PARENT"], "1")
        self.assertEqual(environment.get("PATH"), os.environ.get("PATH"))

    def test_failed_startup_thread_does_not_block_the_next_launch(self):
        # The startup thread fails before it spawns an engine; the reader
        # fails with its engine spawned, which exits before the next launch.
        for name, spawned in (
            ("splash-native-startup", 0),
            ("splash-native-reader-1", 1),
        ):
            with self.subTest(name=name):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, startup_timeout=1
                )
                self.addCleanup(runtime.close)
                with thread_start_refused(name):
                    with self.assertRaisesRegex(
                        engine_runtime.EngineUnhealthy, "cannot start thread"
                    ):
                        runtime.wait_ready(timeout=0.5)
                self.assertTrue(runtime.wait_ready(timeout=0.5))
                self.assertEqual(
                    [p.poll() is None for p in factory.processes],
                    [False] * spawned + [True],
                )
                runtime.close()

    @thresholds(stop_grace=0.01)
    def test_a_failed_console_relay_still_owns_the_engine_until_exit(self):
        old = StuckEngine()
        factory = engine_factory(old)
        runtime = engine_runtime.MultiplexedRuntime(("splash",), startup_timeout=0.2)
        self.addCleanup(runtime.close)
        self.addCleanup(old.release)
        with mock.patch.object(runtime, "_spawn", lambda command: factory()):
            with thread_start_refused("splash-engine-console"):
                with self.assertRaisesRegex(
                    engine_runtime.EngineUnhealthy, "cannot start thread"
                ):
                    runtime.wait_ready()
            self.assertFalse(runtime.wait_for_failed_exit())
            self.assertTrue(runtime.exit_overdue)
            with self.assertRaisesRegex(
                engine_runtime.EngineUnhealthy, "has not exited"
            ):
                runtime.wait_ready()
            self.assertEqual(factory.made, [old])
            old.release()
            self.assertTrue(runtime.wait_ready())
            self.assertFalse(runtime.exit_overdue)
            self.assertEqual(len(factory.made), 2)

    @thresholds(stop_grace=0.01)
    def test_an_expired_spawn_cannot_overlap_its_replacement(self):
        old = StuckEngine()
        factory = engine_factory(old)
        release = threading.Event()
        started = threading.Event()

        def launch():
            process = factory()
            if process is old:
                started.set()
                release.wait()
            return process

        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=launch, startup_timeout=0.3
        )
        self.addCleanup(runtime.close)
        self.addCleanup(old.release)
        self.addCleanup(release.set)

        def launches_done():
            # Every launch so far has published its engine or given up.
            self.assertTrue(runtime._launch_lock.acquire(timeout=5))
            runtime._launch_lock.release()

        runtime.start()
        self.assertTrue(started.wait(1))
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "timed out"):
            runtime.wait_ready()
        # The engine still being spawned holds up the next start as one that
        # has not exited would, and so does not count as a failed start.
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "has not exited"):
            runtime.wait_ready()
        self.assertFalse(runtime.wait_for_failed_exit())
        self.assertTrue(runtime.exit_overdue)
        self.assertEqual(factory.made, [old])
        release.set()
        launches_done()
        # The late engine is the one the next start waits for.
        with self.assertRaisesRegex(
            engine_runtime.EngineUnhealthy, rf"\(pid {old.pid}\) has not exited"
        ):
            runtime.wait_ready()
        self.assertEqual(factory.made, [old])
        old.release()
        launches_done()
        self.assertTrue(runtime.wait_ready())
        self.assertFalse(runtime.exit_overdue)
        self.assertEqual(len(factory.made), 2)

    def test_start_spawns_the_engine_and_returns_before_its_ready(self):
        """The server starts the engine and loads its tokenizer meanwhile:
        start() spawns it without waiting for Ready, and wait_ready() then
        waits for that same engine."""
        process = FakeProcess(initial_output=b"")
        made = []

        def factory():
            made.append(process)
            return process

        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)
        runtime.start()
        self.assertEqual(made, [process])
        self.assertFalse(runtime.ready)
        process.send(READY)
        self.assertTrue(runtime.wait_ready(timeout=5))
        self.assertEqual(made, [process])

    def test_a_relaunch_after_a_start_ready_before_its_wait_starts_an_engine(self):
        """The engine start() began is Ready before the server waits for it;
        the first wait takes that start, so a wait after the engine fails
        starts a new one."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)

        runtime.start()
        wait_until(lambda: runtime.ready)
        self.assertTrue(runtime.wait_ready(timeout=5))
        factory.processes[0].close_stdout()
        wait_until(lambda: not runtime.ready)
        self.assertTrue(runtime.wait_ready(timeout=5))
        self.assertEqual(len(factory.processes), 2)

    def test_serving_held_fences_no_failure_until_its_caller_is_done(self):
        """serving_held answers whether the engine serves with the state lock
        held while its caller acts on the answer: an engine whose output ends
        then is fenced only once the caller is done, and one that failed
        answers that it does not serve."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)
        self.assertTrue(runtime.wait_ready(timeout=5))
        with runtime.serving_held() as serving:
            self.assertTrue(serving)
            # The reader finds the output's end and fails the engine, under
            # the lock this caller holds.
            factory.processes[0].close_stdout()
            time.sleep(0.3)
            self.assertTrue(runtime.ready)
        deadline = time.monotonic() + 2
        while runtime.ready:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.005)
        with runtime.serving_held() as serving:
            self.assertFalse(serving)

    def test_direct_admission_and_out_of_order_demultiplexing(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory,
            pending_limit=4,
            eager_start=True,
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]

        requests = (
            request(
                100,
                priority=wire.RequestPriority.FOREGROUND,
                deadline=9.0,
                seed=55,
            ),
            request(
                200,
                sampling=wire.SamplingParameters(0.7, 0.9, 16, 0.5, -0.25, 1.1, 0.05),
                seed=66,
            ),
            request(
                300,
                constraint=wire.ConstraintMode.TOKEN_MASK,
                mask_provider=lambda event: (
                    array(
                        "I", (1,) * (event.words_per_mask * event.mask_rows)
                    ).tobytes(),
                    (),
                ),
            ),
            request(400, priority=wire.RequestPriority.BACKGROUND),
        )
        callbacks = []
        event_types = {}
        starts = {}
        streamed = {}
        callback_lock = threading.Lock()
        callbacks_complete = threading.Event()

        def submit(index):
            def event(call, message):
                with callback_lock:
                    event_types.setdefault(call.request_id, []).append(type(message))
                    if isinstance(message, wire.StartEvent):
                        starts[call.request_id] = message
                    if isinstance(message, wire.TokensEvent):
                        streamed.setdefault(call.request_id, []).extend(message.tokens)

            def completed(call):
                with callback_lock:
                    callbacks.append(call.request_id)
                    if len(callbacks) == len(requests):
                        callbacks_complete.set()

            return runtime.submit(
                requests[index],
                on_event=event,
                on_complete=completed,
            )

        submitted_wall = time.time_ns() // 1000
        submitted_at = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as executor:
            calls = list(executor.map(submit, range(4)))
        written_wall = time.time_ns() // 1000

        frames = process.stdin.wait_for(wire.RequestFrame, count=4)
        self.assertEqual(runtime.pending_count, 4)
        self.assertEqual(
            {frame.request_id for frame in frames}, {c.request_id for c in calls}
        )
        with mock.patch.object(wire, "serialize_message") as serialize:
            with self.assertRaises(engine_runtime.PendingLimitExceeded):
                runtime.submit(request(500))
            serialize.assert_not_called()

        expected = {tuple(item.frame.prompt_tokens): item for item in requests}
        for frame, raw in process.stdin.records_of(wire.RequestFrame):
            source = expected[tuple(frame.prompt_tokens)]
            self.assertEqual(frame.priority, source.frame.priority)
            self.assertEqual(
                raw[wire.FRAME_HEADER_BYTES + 8], int(source.frame.priority)
            )
            # Stamped once, at submission, from the monotonic deadline.
            self.assertGreater(frame.remaining_deadline_micros, 0)
            self.assertLessEqual(
                frame.remaining_deadline_micros,
                (source.deadline - submitted_at) * 1_000_000,
            )
            self.assertLessEqual(
                submitted_wall,
                frame.absolute_deadline_unix_micros - frame.remaining_deadline_micros,
            )
            self.assertLessEqual(
                frame.absolute_deadline_unix_micros - frame.remaining_deadline_micros,
                written_wall,
            )
            self.assertEqual(
                frame.logical_max_output_tokens,
                source.frame.logical_max_output_tokens,
            )
            self.assertEqual(frame.sampling, f32_sampling(source.frame.sampling))
            self.assertEqual(frame.seed, source.frame.seed)
            self.assertEqual(frame.constraint, source.frame.constraint)

        reverse_calls = list(reversed(calls))
        for index, call in enumerate(reverse_calls):
            send_success(
                process,
                call,
                lane=index,
                tokens=(1000 + index, 2000 + index, 3000 + index),
            )

        for index, call in enumerate(reverse_calls):
            call.result(1.0)
            self.assertEqual(
                streamed[call.request_id], [1000 + index, 2000 + index, 3000 + index]
            )
            self.assertEqual(starts[call.request_id].lane, index)
        self.assertTrue(callbacks_complete.wait(1.0))
        self.assertEqual(callbacks, [call.request_id for call in reverse_calls])
        for call in calls:
            self.assertEqual(
                event_types[call.request_id],
                [wire.StartEvent, wire.TokensEvent, wire.TokensEvent],
            )
        self.assertEqual(runtime.pending_count, 0)
        self.assertTrue(runtime.ready)
        self.assertEqual(runtime.restart_count, 0)

    def test_result_is_available_before_completion_callback_finishes(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        callback_entered = threading.Event()
        callback_release = threading.Event()
        callback_complete = threading.Event()

        def completed(call):
            callback_entered.set()
            if callback_release.wait(5.0):
                callback_complete.set()

        call = runtime.submit(request(100), on_complete=completed)
        send_success(factory.processes[0], call)
        try:
            self.assertTrue(callback_entered.wait(1.0))
            self.assertEqual(call.result(1.0).completion_tokens, 3)
            self.assertFalse(callback_complete.is_set())
        finally:
            callback_release.set()
        self.assertTrue(callback_complete.wait(1.0))

    def test_tokens_require_start_and_exactly_contiguous_offsets(self):
        cases = (
            ("before_start", (), 0, (10,), "before StartEvent"),
            ("gap", ((0, (10,)),), 2, (11,), "leaves a gap"),
            (
                "overlap",
                ((0, (10, 11)),),
                1,
                (12,),
                "overlaps or duplicates",
            ),
            (
                "duplicate",
                ((0, (10,)),),
                0,
                (10,),
                "overlaps or duplicates",
            ),
        )
        for name, valid_chunks, bad_offset, bad_tokens, message in cases:
            with self.subTest(name=name):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                process = factory.processes[0]
                call = runtime.submit(request(11))
                try:
                    if name != "before_start":
                        process.send(wire.StartEvent(call.request_id, 0, 0))
                    for offset, tokens in valid_chunks:
                        process.send(wire.TokensEvent(call.request_id, offset, tokens))
                    process.send(
                        wire.TokensEvent(call.request_id, bad_offset, bad_tokens)
                    )
                    with self.assertRaisesRegex(engine_runtime.ProtocolFatal, message):
                        call.result(1.0)
                    self.assertFalse(runtime.ready)
                finally:
                    runtime.close()

    def test_done_requires_consistent_order_counts_and_finish_reason(self):
        cases = (
            ("before_start", False, (), wire.FinishReason.STOP, 2, 0, "before Start"),
            (
                "uncancelled_before_start",
                False,
                (),
                wire.FinishReason.CANCELLED,
                2,
                0,
                "before Start",
            ),
            ("prompt_count", True, (), wire.FinishReason.STOP, 1, 0, "prompt count"),
            (
                "completion_count",
                True,
                ((0, (10, 11)),),
                wire.FinishReason.STOP,
                2,
                1,
                "streamed count 2",
            ),
            (
                "logical_max",
                True,
                (),
                wire.FinishReason.STOP,
                2,
                33,
                "exceeds logical maximum 32",
            ),
            (
                "short_length",
                True,
                ((0, (10,)),),
                wire.FinishReason.LENGTH,
                2,
                1,
                "expected logical maximum 32",
            ),
        )
        for (
            name,
            started,
            chunks,
            reason,
            prompt_count,
            completion_count,
            message,
        ) in cases:
            with self.subTest(name=name):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                process = factory.processes[0]
                call = runtime.submit(request(12))
                try:
                    if started:
                        process.send(wire.StartEvent(call.request_id, 0, 0))
                    for offset, tokens in chunks:
                        process.send(wire.TokensEvent(call.request_id, offset, tokens))
                    process.send(
                        wire.DoneEvent(
                            call.request_id,
                            reason,
                            prompt_count,
                            completion_count,
                            10,
                            20,
                            30,
                            (),
                        )
                    )
                    with self.assertRaisesRegex(engine_runtime.ProtocolFatal, message):
                        call.result(1.0)
                    self.assertFalse(runtime.ready)
                finally:
                    runtime.close()

    def test_length_done_at_logical_max_is_valid(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(request(13, logical_max_output_tokens=3))
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.TokensEvent(call.request_id, 0, (20, 21)))
        process.send(wire.TokensEvent(call.request_id, 2, (22,)))
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.LENGTH, 2, 3, 10, 20, 30, ()
            )
        )

        result = call.result(1.0)
        self.assertEqual(result.completion_tokens, 3)
        self.assertEqual(result.reason, wire.FinishReason.LENGTH)

    def test_bounded_length_done_ends_short_of_the_logical_max(self):
        # A bound of the engine's own, the SSD cache's quota or the memory a
        # lone lane could not grow past, ends a request before its logical
        # maximum; a bounded end at that maximum breaks the protocol.
        for completion, valid in ((2, True), (3, False)):
            with self.subTest(completion=completion):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                self.addCleanup(runtime.close)
                process = factory.processes[0]
                call = runtime.submit(request(15, logical_max_output_tokens=3))
                process.send(wire.StartEvent(call.request_id, 0, 0))
                process.send(
                    wire.TokensEvent(
                        call.request_id, 0, tuple(range(20, 20 + completion))
                    )
                )
                process.send(
                    wire.DoneEvent(
                        call.request_id,
                        wire.FinishReason.LENGTH,
                        2,
                        completion,
                        10,
                        20,
                        30,
                        (),
                        bounded=True,
                    )
                )
                if valid:
                    result = call.result(1.0)
                    self.assertTrue(result.bounded)
                    self.assertEqual(result.completion_tokens, completion)
                else:
                    with self.assertRaisesRegex(
                        engine_runtime.ProtocolFatal, "fewer than logical maximum 3"
                    ):
                        call.result(1.0)

    def test_stop_done_at_logical_max_is_valid(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(request(14, logical_max_output_tokens=3))
        send_success(process, call, tokens=(20, 21, 22))

        result = call.result(1.0)
        self.assertEqual(result.completion_tokens, 3)
        self.assertEqual(result.reason, wire.FinishReason.STOP)

    def test_cancel_is_a_correlated_frame(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        events = []
        call = runtime.submit(
            request(10), on_event=lambda _call, event: events.append(event)
        )

        self.assertTrue(call.cancel())
        self.assertFalse(call.cancel())
        cancel = process.stdin.wait_for(wire.CancelFrame)[0]
        self.assertEqual(cancel.request_id, call.request_id)
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        result = call.result(1.0)
        self.assertEqual(result.reason, wire.FinishReason.CANCELLED)
        self.assertEqual(events, [])
        self.assertEqual(result.completion_tokens, 0)
        self.assertFalse(call.cancel())

    def test_generation_prompt_tokens_reach_the_request_frame(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        runtime.submit(request(10, generation_prompt_tokens=1))
        frame = factory.processes[0].stdin.wait_for(wire.RequestFrame)[0]
        self.assertEqual(frame.generation_prompt_tokens, 1)

    def test_score_request_passes_slots_and_returns_option_logits(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(
            request(10, logical_max_output_tokens=0, score_tokens=(101, 202, 303))
        )
        frame = process.stdin.wait_for(wire.RequestFrame)[0]
        self.assertEqual(frame.score_tokens, (101, 202, 303))
        self.assertEqual(frame.logical_max_output_tokens, 0)
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(
            wire.DoneEvent(
                call.request_id,
                wire.FinishReason.STOP,
                2,
                0,
                100,
                0,
                350,
                (1.5, -2.25, 0.5),
            )
        )
        result = call.result(1.0)
        self.assertEqual(result.completion_tokens, 0)
        self.assertEqual(result.option_logits, (1.5, -2.25, 0.5))

    def test_score_done_rejects_invalid_terminal_results(self):
        for reason, logits, decode_micros in (
            (wire.FinishReason.STOP, (1.5, -2.25), 0),
            (wire.FinishReason.LENGTH, (), 0),
            (wire.FinishReason.STOP, (1.5, -2.25, 0.5), 1),
        ):
            with self.subTest(
                reason=reason, logits=logits, decode_micros=decode_micros
            ):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                process = factory.processes[0]
                call = runtime.submit(
                    request(
                        10,
                        logical_max_output_tokens=0,
                        score_tokens=(101, 202, 303),
                    )
                )
                try:
                    process.send(wire.StartEvent(call.request_id, 0, 0))
                    process.send(
                        wire.DoneEvent(
                            call.request_id,
                            reason,
                            2,
                            0,
                            100,
                            decode_micros,
                            350,
                            logits,
                        )
                    )
                    with self.assertRaises(engine_runtime.ProtocolFatal):
                        call.result(1.0)
                    self.assertFalse(runtime.ready)
                finally:
                    runtime.close()

    def test_generation_done_with_option_logits_is_fatal(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        process = factory.processes[0]
        call = runtime.submit(request(10))
        try:
            process.send(wire.StartEvent(call.request_id, 0, 0))
            process.send(
                wire.DoneEvent(
                    call.request_id,
                    wire.FinishReason.STOP,
                    2,
                    0,
                    100,
                    0,
                    350,
                    (1.5, -2.25),
                )
            )
            with self.assertRaisesRegex(engine_runtime.ProtocolFatal, "option logits"):
                call.result(1.0)
            self.assertFalse(runtime.ready)
        finally:
            runtime.close()

    def test_stop_is_a_correlated_frame_that_latches_the_call(self):
        mask_requests = []

        def provider(event):
            mask_requests.append(event)
            return array(
                "I", (1,) * (event.words_per_mask * event.mask_rows)
            ).tobytes(), ()

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(
            request(
                32,
                constraint=wire.ConstraintMode.TOKEN_MASK,
                mask_provider=provider,
            )
        )
        process.send(wire.StartEvent(call.request_id, 0, 0))

        self.assertTrue(call.stop())
        stop = process.stdin.wait_for(wire.StopFrame)[0]
        self.assertFalse(call.cancel())
        self.assertFalse(call.stop())
        process.send(
            wire.MaskRequestEvent(call.request_id, 89, 2, (5, 6), (wire.NO_PARENT, 0))
        )
        process.send(
            wire.DoneEvent(call.request_id, wire.FinishReason.STOP, 2, 0, 0, 0, 10, ())
        )
        result = call.result(1.0)

        self.assertEqual(stop.request_id, call.request_id)
        self.assertEqual(result.reason, wire.FinishReason.STOP)
        self.assertEqual(mask_requests, [])
        self.assertEqual(process.stdin.messages(wire.CancelFrame), [])
        self.assertEqual(process.stdin.messages(wire.MaskResponseFrame), [])
        self.assertTrue(runtime.ready)

    def test_cancel_latches_the_call_against_a_later_stop(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(request(33))

        self.assertTrue(call.cancel())
        process.stdin.wait_for(wire.CancelFrame)
        self.assertFalse(call.stop())
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        result = call.result(1.0)

        self.assertEqual(result.reason, wire.FinishReason.CANCELLED)
        self.assertEqual(process.stdin.messages(wire.StopFrame), [])
        self.assertEqual(len(process.stdin.messages(wire.CancelFrame)), 1)

    def test_cancelled_score_done_returns_no_logits(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(
            request(10, logical_max_output_tokens=0, score_tokens=(101, 202))
        )
        self.assertTrue(call.cancel())
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        result = call.result(1.0)
        self.assertEqual(result.reason, wire.FinishReason.CANCELLED)
        self.assertEqual(result.option_logits, ())

    def test_read_done_checks_no_decoding_and_no_logits(self):
        # A request that produces no output and carries no score tokens is a
        # read: its frame passes validation with 0 output tokens, and its
        # Done reports no decoding, ends in STOP and returns no option logits.
        for logits, decode_micros, fatal in (
            ((), 0, False),
            ((1.5,), 0, True),
            ((), 1, True),
        ):
            with self.subTest(logits=logits, decode_micros=decode_micros):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                process = factory.processes[0]
                call = runtime.submit(
                    request(
                        10,
                        logical_max_output_tokens=0,
                        flags=wire.RequestFlag.READ_PROMPT,
                    )
                )
                frame = process.stdin.wait_for(wire.RequestFrame)[0]
                self.assertEqual(frame.score_tokens, ())
                self.assertEqual(frame.logical_max_output_tokens, 0)
                try:
                    process.send(wire.StartEvent(call.request_id, 0, 0))
                    process.send(
                        wire.DoneEvent(
                            call.request_id,
                            wire.FinishReason.STOP,
                            2,
                            0,
                            100,
                            decode_micros,
                            350,
                            logits,
                        )
                    )
                    if fatal:
                        with self.assertRaises(engine_runtime.ProtocolFatal):
                            call.result(1.0)
                        self.assertFalse(runtime.ready)
                    else:
                        result = call.result(1.0)
                        self.assertEqual(result.completion_tokens, 0)
                        self.assertEqual(result.option_logits, ())
                finally:
                    runtime.close()

    def test_generate_is_the_blocking_convenience_over_direct_submit(self):
        def handler(process, message):
            if not isinstance(message, wire.RequestFrame):
                return
            process.send(wire.StartEvent(message.request_id, 2, 1))
            process.send(wire.TokensEvent(message.request_id, 0, (41, 42)))
            process.send(
                wire.DoneEvent(
                    message.request_id,
                    wire.FinishReason.STOP,
                    len(message.prompt_tokens),
                    2,
                    10,
                    20,
                    35,
                    (),
                )
            )

        factory = FakeFactory(handler)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        events = []
        call = runtime.submit(
            request(15), on_event=lambda _call, event: events.append(event)
        )
        result = call.result(1.0)
        self.assertEqual(result.completion_tokens, 2)
        self.assertEqual(events[0].matched_prompt_tokens, 1)

    def test_mask_response_preserves_both_ids_and_exact_word_count(self):
        provider_thread = []
        provider_called = threading.Event()

        def provider(event):
            provider_thread.append(threading.current_thread().name)
            provider_called.set()
            return array(
                "I", range(1, event.words_per_mask * event.mask_rows + 1)
            ).tobytes(), ()

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True, mask_workers=1
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(
            request(
                20,
                constraint=wire.ConstraintMode.TOKEN_MASK,
                mask_provider=provider,
            )
        )

        process.send(
            wire.MaskRequestEvent(
                call.request_id, 987, 2, (5, 6, 7), (wire.NO_PARENT, 0, 1)
            )
        )
        response = process.stdin.wait_for(wire.MaskResponseFrame)[0]
        self.assertTrue(provider_called.is_set())
        self.assertTrue(provider_thread[0].startswith("splash-mask"))
        self.assertEqual(response.request_id, call.request_id)
        self.assertEqual(response.mask_request_id, 987)
        self.assertEqual(response.mask_words, array("I", range(1, 9)).tobytes())
        send_success(process, call)
        self.assertEqual(call.result(1.0).completion_tokens, 3)

    def test_bad_mask_size_cancels_and_fails_only_that_call(self):
        for mask, message in (
            (array("I", (1,)).tobytes(), "returned 4 bytes; expected 24$"),
            (None, "returned NoneType; expected 24 bytes$"),
        ):
            with self.subTest(message=message):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                self.addCleanup(runtime.close)
                process = factory.processes[0]
                bad = runtime.submit(
                    request(
                        30,
                        constraint=wire.ConstraintMode.TOKEN_MASK,
                        mask_provider=lambda _event, mask=mask: (mask, ()),
                    )
                )
                healthy = runtime.submit(request(40))

                process.send(wire.StartEvent(bad.request_id, 0, 0))
                process.send(
                    wire.MaskRequestEvent(
                        bad.request_id, 88, 2, (5, 6), (wire.NO_PARENT, 0)
                    )
                )
                cancel = process.stdin.wait_for(wire.CancelFrame)[0]
                self.assertEqual(cancel.request_id, bad.request_id)
                process.send(
                    wire.DoneEvent(
                        bad.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
                    )
                )
                with self.assertRaisesRegex(
                    engine_runtime.MaskComputationFailed, message
                ):
                    bad.result(1.0)
                send_success(process, healthy)
                self.assertEqual(healthy.result(1.0).completion_tokens, 3)
                self.assertTrue(runtime.ready)

    def image_request(self, provider, **options):
        """A request of two images, a token each, whose pixels `provider`
        gives."""
        spans = tuple(wire.ImageSpan(index, 1, 2, 2, index, 9) for index in (1, 2))
        return request(
            10,
            prompt_tokens=(5, 6, 6, 7),
            image_spans=spans,
            pixel_provider=provider,
            **options,
        )

    def test_a_queued_pixel_task_releases_its_cancelled_source(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        tasks = []
        queued = threading.Event()

        def enqueue(task):
            tasks.append(task)
            queued.set()

        provider = mock.Mock()
        mask = mock.Mock()
        source = weakref.ref(provider)
        constraint = weakref.ref(mask)
        with mock.patch.object(runtime._pixel_executor, "submit", side_effect=enqueue):
            call = runtime.submit(
                self.image_request(
                    provider,
                    constraint=wire.ConstraintMode.TOKEN_MASK,
                    mask_provider=mask,
                )
            )
            del provider, mask
            process.send(wire.PixelsRequestEvent(call.request_id, (0,)))
            self.assertTrue(queued.wait(2))
            self.assertTrue(call.cancel())
            process.send(
                wire.DoneEvent(
                    call.request_id, wire.FinishReason.CANCELLED, 4, 0, 0, 0, 10, ()
                )
            )
            call.result(2)
            self.assertIsNone(source())
            # A mask provider may itself capture the job and its input.
            self.assertIsNone(constraint())
            tasks.pop()()
            self.assertFalse(process.stdin.messages(wire.ImagePixelsFrame))

    def test_the_pixels_the_engine_asks_for_go_one_image_a_frame(self):
        given = []

        def provider(span):
            given.append((span, threading.current_thread().name))
            return bytes([span]) * (2 * 16 * 2 * 16 * 3)

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(self.image_request(provider))
        (written,) = process.stdin.wait_for(wire.RequestFrame)
        self.assertEqual(len(written.image_spans), 2)
        process.send(wire.PixelsRequestEvent(call.request_id, (0, 1)))
        frames = process.stdin.wait_for(wire.ImagePixelsFrame, count=2)
        self.assertEqual(
            [(frame.request_id, frame.span, frame.pixels[:1]) for frame in frames],
            [(call.request_id, 0, b"\0"), (call.request_id, 1, b"\1")],
        )
        self.assertEqual([span for span, _ in given], [0, 1])
        self.assertTrue(given[0][1].startswith("splash-image-pixels"))
        # Reclaiming an image during scheduling can require it again.
        process.send(wire.PixelsRequestEvent(call.request_id, (0,)))
        frames = process.stdin.wait_for(wire.ImagePixelsFrame, count=3)
        self.assertEqual(frames[2], frames[0])
        self.assertEqual([span for span, _ in given], [0, 1, 0])
        send_success(process, call)
        self.assertEqual(call.result(1.0).completion_tokens, 3)

    def test_a_pixel_error_releases_the_source_even_with_a_chained_cause(self):
        # A decoder's error and the error reporting it both have frames
        # holding the source. Keep the failure to report, without the source.
        class Source:
            def __call__(self, span):
                try:
                    raise OSError("decode failed")
                except OSError as error:
                    raise ValueError("image unavailable") from error

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        provider = Source()
        source = weakref.ref(provider)
        call = runtime.submit(self.image_request(provider))
        del provider
        process.send(wire.PixelsRequestEvent(call.request_id, (0,)))
        self.assertEqual(
            process.stdin.wait_for(wire.CancelFrame)[0].request_id, call.request_id
        )
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 4, 0, 0, 0, 10, ()
            )
        )
        with self.assertRaises(engine_runtime.PixelsUnavailable) as failed:
            call.result(2)
        self.assertIsInstance(failed.exception.cause, ValueError)
        self.assertEqual(str(failed.exception), "image unavailable")
        runtime.close()
        self.assertIsNone(source())

    def test_pixels_that_cannot_be_given_end_their_request_alone(self):
        cause = ValueError("the image cannot be decoded again")

        def provider(_span):
            raise cause

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(self.image_request(provider))
        healthy = runtime.submit(request(40))
        process.send(wire.PixelsRequestEvent(call.request_id, (1,)))
        cancel = process.stdin.wait_for(wire.CancelFrame)[0]
        self.assertEqual(cancel.request_id, call.request_id)
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 4, 0, 0, 0, 10, ()
            )
        )
        with self.assertRaises(engine_runtime.PixelsUnavailable) as failed:
            call.result(1.0)
        self.assertIs(failed.exception.cause, cause)
        self.assertEqual(process.stdin.messages(wire.ImagePixelsFrame), [])
        send_success(process, healthy)
        self.assertEqual(healthy.result(1.0).completion_tokens, 3)
        self.assertTrue(runtime.ready)

    def test_pixels_of_an_image_a_request_does_not_have_are_protocol_fatal(self):
        for submitted, span in ((request(10), 0), (self.image_request(bytes), 2)):
            with self.subTest(span=span):
                factory = FakeFactory()
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, eager_start=True
                )
                self.addCleanup(runtime.close)
                call = runtime.submit(submitted)
                factory.processes[0].send(
                    wire.PixelsRequestEvent(call.request_id, (span,))
                )
                with self.assertRaisesRegex(
                    engine_runtime.ProtocolFatal,
                    "pixels of an image the request does not have",
                ):
                    call.result(1.0)
                self.assertFalse(runtime.ready)

    def test_an_image_request_and_its_pixel_provider_go_together(self):
        spans = (wire.ImageSpan(1, 1, 2, 2, 1, 9),)
        for image_spans, pixel_provider in ((spans, None), ((), bytes)):
            with self.subTest(image_spans=image_spans):
                with self.assertRaisesRegex(ValueError, "exactly one pixel provider"):
                    request(
                        10,
                        prompt_tokens=(5, 6, 7),
                        image_spans=image_spans,
                        pixel_provider=pixel_provider,
                    )

    def test_token_mask_mode_and_provider_go_together(self):
        def provider(_event):
            return b""

        for constraint, mask_provider in (
            (wire.ConstraintMode.TOKEN_MASK, None),
            (wire.ConstraintMode.NONE, provider),
        ):
            with self.subTest(constraint=constraint):
                with self.assertRaisesRegex(ValueError, "exactly one mask provider"):
                    request(
                        10,
                        constraint=constraint,
                        mask_provider=mask_provider,
                    )

    def test_mask_request_for_unconstrained_request_is_protocol_fatal(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(request(10))
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.MaskRequestEvent(call.request_id, 88, 2, (), ()))
        with self.assertRaisesRegex(
            engine_runtime.ProtocolFatal, "token mask for an unconstrained request"
        ):
            call.result(1.0)
        self.assertFalse(runtime.ready)

    def test_mask_failure_marks_the_call_cancelled_and_writes_one_cancel(self):
        computed = []

        def provider(event):
            computed.append(event.mask_request_id)
            return b"", ()

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(
            request(
                30,
                constraint=wire.ConstraintMode.TOKEN_MASK,
                mask_provider=provider,
            )
        )
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.MaskRequestEvent(call.request_id, 88, 2, (), ()))
        process.stdin.wait_for(wire.CancelFrame)
        self.assertTrue(call.end_requested)
        self.assertFalse(call.cancel())
        process.send(wire.MaskRequestEvent(call.request_id, 89, 2, (), ()))
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        with self.assertRaises(engine_runtime.MaskComputationFailed):
            call.result(1.0)
        self.assertEqual(len(process.stdin.messages(wire.CancelFrame)), 1)
        self.assertEqual(computed, [88])

    def test_event_callback_error_cancels_once_and_is_the_call_result(self):
        failures = [ValueError("first"), ValueError("second")]

        def on_event(_call, event):
            if isinstance(event, wire.TokensEvent):
                raise failures[event.sequence_offset]

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(request(10), on_event=on_event)
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.TokensEvent(call.request_id, 0, (20,)))
        process.stdin.wait_for(wire.CancelFrame)
        process.send(wire.TokensEvent(call.request_id, 1, (21,)))
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 2, 0, 0, 10, ()
            )
        )
        self.assertEqual(call.result(1.0).reason, wire.FinishReason.CANCELLED)
        self.assertIs(call.callback_error, failures[0])
        self.assertIsNone(call.callback_error.__traceback__)
        self.assertEqual(len(process.stdin.messages(wire.CancelFrame)), 1)
        self.assertTrue(runtime.ready)

    def test_cancelled_call_never_writes_a_late_mask_response(self):
        provider_started = threading.Event()
        provider_release = threading.Event()
        provider_finished = threading.Event()

        def provider(event):
            provider_started.set()
            provider_release.wait(1.0)
            provider_finished.set()
            return array(
                "I", (1,) * (event.words_per_mask * event.mask_rows)
            ).tobytes(), ()

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True, mask_workers=1
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        call = runtime.submit(
            request(
                31,
                constraint=wire.ConstraintMode.TOKEN_MASK,
                mask_provider=provider,
            )
        )
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(
            wire.MaskRequestEvent(call.request_id, 89, 2, (5, 6), (wire.NO_PARENT, 0))
        )
        self.assertTrue(provider_started.wait(1.0))
        self.assertTrue(call.cancel())
        cancel = process.stdin.wait_for(wire.CancelFrame)[0]
        self.assertEqual(cancel.request_id, call.request_id)
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        self.assertEqual(call.result(1.0).reason, wire.FinishReason.CANCELLED)
        provider_release.set()
        self.assertTrue(provider_finished.wait(1.0))
        time.sleep(0.02)
        self.assertEqual(process.stdin.messages(wire.MaskResponseFrame), [])
        self.assertTrue(runtime.ready)

    def test_failed_first_worker_releases_its_request_and_can_retry(self):
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=FakeFactory(), pending_limit=1
        )
        self.addCleanup(runtime.close)
        job = self.image_request(
            lambda _: b"",
            constraint=wire.ConstraintMode.TOKEN_MASK,
            mask_provider=lambda _: (b"", ()),
        )
        for pool, submit, event in (
            (
                runtime._mask_executor,
                runtime._submit_mask,
                wire.MaskRequestEvent(1, 1, 1, (), ()),
            ),
            (
                runtime._pixel_executor,
                runtime._submit_pixels,
                wire.PixelsRequestEvent(1, (0,)),
            ),
        ):
            with self.subTest(event=event):
                call = engine_runtime.RuntimeCall(runtime, 1, 1, job, None, None)
                ref = weakref.ref(call)
                with mock.patch.object(
                    threading.Thread, "start", side_effect=RuntimeError
                ):
                    submit(call, event)
                self.assertTrue(call.end_requested)
                del call
                gc.collect()
                self.assertIsNone(ref())
                self.assertEqual(pool.submit(lambda: 42).result(1), 42)

    def test_failed_pool_growth_releases_rejected_work(self):
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=FakeFactory(), mask_workers=2
        )
        self.addCleanup(runtime.close)
        pool = runtime._mask_executor
        release = threading.Event()
        self.addCleanup(release.set)
        busy = pool.submit(release.wait)
        rejected = mock.Mock()
        ref = weakref.ref(rejected)
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                pool.submit(rejected)
        del rejected
        gc.collect()
        self.assertIsNone(ref())
        release.set()
        self.assertTrue(busy.result(1))
        self.assertEqual(pool.submit(lambda: 42).result(1), 42)

    def test_cancel_churn_bounds_mask_queue_and_skips_cancelled_work(self):
        started, release = threading.Event(), threading.Event()
        calls_to_provider = []

        def provider(event):
            calls_to_provider.append(event.request_id)
            started.set()
            release.wait(5.0)
            return array(
                "I", (1,) * (event.words_per_mask * event.mask_rows)
            ).tobytes(), ()

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, pending_limit=2, eager_start=True, mask_workers=1
        )
        self.addCleanup(runtime.close)
        self.addCleanup(release.set)
        process = factory.processes[0]

        def submit_mask():
            call = runtime.submit(
                request(
                    31,
                    constraint=wire.ConstraintMode.TOKEN_MASK,
                    mask_provider=provider,
                )
            )
            call._record_start(wire.StartEvent(call.request_id, 0, 0))
            runtime._submit_mask(
                call,
                wire.MaskRequestEvent(
                    call.request_id, 89, 2, (5, 6), (wire.NO_PARENT, 0)
                ),
            )
            return call

        with mock.patch.object(
            runtime._mask_executor, "submit", wraps=runtime._mask_executor.submit
        ) as submit:
            first = submit_mask()
            self.assertTrue(started.wait(1.0))
            for _ in range(16):
                call = submit_mask()
                call.cancel()
                process.send(
                    wire.DoneEvent(
                        call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
                    )
                )
                try:
                    call.result(1.0)
                except engine_runtime.MaskComputationFailed:
                    pass  # Queue saturation fails only this request.
            self.assertLessEqual(submit.call_count, 2)
        release.set()
        runtime._mask_executor.submit(lambda: None).result(1.0)  # drain small queue
        self.assertEqual(calls_to_provider, [first.request_id])
        first.cancel()
        process.send(
            wire.DoneEvent(
                first.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        first.result(1.0)
        recovered = submit_mask()
        runtime._mask_executor.submit(lambda: None).result(1.0)
        self.assertIn(recovered.request_id, calls_to_provider)
        self.assertTrue(runtime.ready)

    def test_full_mask_queue_fails_the_request_as_retryable(self):
        started, release = threading.Event(), threading.Event()

        def provider(event):
            started.set()
            release.wait(5.0)
            return array(
                "I", (1,) * (event.words_per_mask * event.mask_rows)
            ).tobytes(), ()

        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, pending_limit=1, eager_start=True
        )
        self.addCleanup(runtime.close)
        self.addCleanup(release.set)
        process = factory.processes[0]

        def constrained(token):
            call = runtime.submit(
                request(
                    token,
                    constraint=wire.ConstraintMode.TOKEN_MASK,
                    mask_provider=provider,
                )
            )
            process.send(wire.StartEvent(call.request_id, 0, 0))
            process.send(wire.MaskRequestEvent(call.request_id, 1, 2, (), ()))
            return call

        def cancelled(call):
            process.send(
                wire.DoneEvent(
                    call.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
                )
            )

        abandoned = constrained(1)
        self.assertTrue(started.wait(1.0))
        # Cancellation frees the request slot; its mask job keeps running.
        abandoned.cancel()
        cancelled(abandoned)
        abandoned.result(1.0)
        waiting = constrained(3)
        process.stdin.wait_for(wire.CancelFrame, count=2)
        cancelled(waiting)
        with self.assertRaisesRegex(
            engine_runtime.MaskComputationFailed, "queue is full"
        ) as caught:
            waiting.result(1.0)
        self.assertTrue(caught.exception.retryable)
        self.assertTrue(runtime.ready)

    def test_correlated_status_and_expired_response(self):
        respond = threading.Event()

        def handler(process, message):
            if isinstance(message, wire.StatusRequestFrame) and respond.is_set():
                answer_status(process, message)

        factory = FakeFactory(handler)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]

        with self.assertRaises(TimeoutError):
            runtime.status(timeout=0.02)
        first = process.stdin.messages(wire.StatusRequestFrame)[0]
        process.send(
            wire.StatusJsonEvent(
                first.correlation_id,
                b'{"schema_version":%d,"late":true}' % wire.STATUS_SCHEMA_VERSION,
            )
        )
        respond.set()
        status = runtime.status(timeout=1.0)
        self.assertNotEqual(status.correlation_id, first.correlation_id)
        self.assertEqual(status.json, READY_STATUS)
        self.assertTrue(runtime.ready)

    def test_release_weights_is_answered_by_the_correlated_status(self):
        def handler(process, message):
            if isinstance(message, wire.ReleaseRequestFrame):
                answer_status(process, message)

        factory = FakeFactory(handler)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]

        status = runtime.release_weights(timeout=1.0)
        sent = process.stdin.messages(wire.ReleaseRequestFrame)
        self.assertEqual(len(sent), 1)
        self.assertEqual(status.correlation_id, sent[0].correlation_id)
        self.assertEqual(status.json, READY_STATUS)
        self.assertEqual(process.stdin.messages(wire.StatusRequestFrame), [])

    def gpu_share_runtime(self, factory):
        launches = []

        def command(_first):
            launches.append(runtime.gpu_share)
            return ("engine",)

        runtime = engine_runtime.MultiplexedRuntime(
            ("engine",),
            relaunch_command=command,
            process_factory=factory,
            eager_start=True,
        )
        self.addCleanup(runtime.close)
        return runtime, launches

    def check_relaunched_share(self, runtime, factory, launches, expected):
        factory.processes[0].close_stdout()
        self.assertTrue(runtime._generation_failed.wait(2))
        self.assertTrue(runtime.wait_ready(2))
        self.assertEqual(launches, [expected])

    def test_a_gpu_share_is_answered_by_the_correlated_status_and_kept(self):
        # The share written to the engine is the one a relaunched engine
        # starts with (gpu_share), answered or not: the engine takes its
        # frames in order, so one it has not answered yet it takes later.
        answering = threading.Event()
        answering.set()

        def handler(process, message):
            if isinstance(message, wire.GpuShareFrame) and answering.is_set():
                answer_status(process, message)

        factory = FakeFactory(handler)
        runtime, launches = self.gpu_share_runtime(factory)
        process = factory.processes[0]
        self.assertIsNone(runtime.gpu_share)

        status = runtime.set_gpu_share(60, timeout=1.0)
        sent = process.stdin.messages(wire.GpuShareFrame)
        self.assertEqual([share.percent for share in sent], [60])
        self.assertEqual(status.correlation_id, sent[0].correlation_id)
        self.assertEqual(status.json, READY_STATUS)
        self.assertEqual(runtime.gpu_share, 60)
        answering.clear()
        self.assertIsNone(runtime.set_gpu_share(50, timeout=0.02))
        self.assertEqual(
            [share.percent for share in process.stdin.messages(wire.GpuShareFrame)],
            [60, 50],
        )
        self.assertEqual(runtime.gpu_share, 50)
        self.check_relaunched_share(runtime, factory, launches, 50)

    def test_racing_gpu_shares_keep_the_one_written_last(self):
        # Two shares set at once are kept in the order their frames reach the
        # engine, whichever caller resumes first after its write.
        factory = FakeFactory(answer_status)
        runtime, launches = self.gpu_share_runtime(factory)
        process = factory.processes[0]
        write = runtime._write_bytes
        first_written, second_done = threading.Event(), threading.Event()

        def written_then_descheduled(encoded, generation, **arguments):
            write(encoded, generation, **arguments)
            if threading.current_thread().name == "first":
                first_written.set()
                second_done.wait(2.0)

        runtime._write_bytes = written_then_descheduled
        first = threading.Thread(
            target=runtime.set_gpu_share, args=(75, 1.0), name="first"
        )
        first.start()
        self.assertTrue(first_written.wait(2.0))
        runtime.set_gpu_share(50, timeout=1.0)
        second_done.set()
        first.join(2.0)
        sent = process.stdin.messages(wire.GpuShareFrame)
        self.assertEqual([share.percent for share in sent], [75, 50])
        self.assertEqual(runtime.gpu_share, 50)
        self.check_relaunched_share(runtime, factory, launches, 50)

    def test_a_relaunch_observes_an_acknowledged_share_before_the_writer_returns(self):
        received = threading.Event()
        release = threading.Event()
        written = threading.Event()
        factory = FakeFactory(answer_status)
        runtime, launches = self.gpu_share_runtime(factory)
        record = runtime._crash_trace.record_bytes
        dispatch = runtime._dispatch_status

        def pause(generation, direction, data):
            record(generation, direction, data)
            if direction == "client_to_engine":
                written.set()
                self.assertTrue(release.wait(5))

        def answered(event):
            dispatch(event)
            received.set()

        runtime._crash_trace.record_bytes = pause
        runtime._dispatch_status = answered
        with ThreadPoolExecutor(1) as pool:
            change = pool.submit(runtime.set_gpu_share, 75, 4)
            try:
                self.assertTrue(written.wait(2))
                self.assertTrue(received.wait(2))
                factory.processes[0].close_stdout()
                self.assertTrue(runtime._generation_failed.wait(2))
                # A caller can time out while the shared relaunch waits for the writer.
                with self.assertRaises(TimeoutError):
                    runtime.wait_ready(0.2)
            finally:
                release.set()
            self.assertEqual(change.result(2).json, READY_STATUS)
        self.assertTrue(runtime.wait_ready(2))
        self.assertEqual(launches, [75])

    def test_a_gpu_share_never_written_is_not_kept(self):
        # A frame the runtime could not write sets nothing.
        factory = FakeFactory(answer_status)
        runtime, launches = self.gpu_share_runtime(factory)
        runtime.set_gpu_share(60, timeout=1.0)
        with mock.patch.object(
            runtime, "_write_bytes", side_effect=TimeoutError("write timed out")
        ):
            with self.assertRaises(TimeoutError):
                runtime.set_gpu_share(50, timeout=0.5)
        self.assertEqual(runtime.gpu_share, 60)
        self.check_relaunched_share(runtime, factory, launches, 60)

    @fast_liveness_probe
    def test_liveness_start_failure_leaves_the_next_submission_monitored(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, pending_limit=1, eager_start=True
        )
        self.addCleanup(runtime.close)
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError):
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "monitor"):
                runtime.submit(request(1))
        self.assertEqual(factory.processes[0].stdin.messages(wire.RequestFrame), [])
        self.assertEqual(runtime.pending_count, 0)
        self.assertTrue(runtime.ready)

        # One thread must cover the next probe too, even if no more start.
        call = runtime.submit(request(2))
        stream = factory.processes[0].stdin
        first = stream.wait_for(wire.StatusRequestFrame)[0]
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError):
            answer_status(factory.processes[0], first)
            stream.wait_for(wire.StatusRequestFrame, count=2, timeout=1)
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "did not answer"):
            call.result(2)
        self.assertTrue(runtime.wait_ready(2))
        replacement = runtime.submit(request(3))
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "did not answer"):
            replacement.result(2)

    @fast_liveness_probe
    def test_the_probe_holds_each_end_to_its_acknowledgement_deadline(self):
        answering = threading.Event()
        answering.set()

        def handler(process, message):
            if isinstance(message, wire.StatusRequestFrame) and answering.is_set():
                answer_status(process, message)

        factory = FakeFactory(handler)
        # The status answer the test holds back below is not overdue.
        with thresholds(end_acknowledgement=0.2, status_answer=2.0):
            runtime = engine_runtime.MultiplexedRuntime(
                process_factory=factory, eager_start=True
            )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        first, second = runtime.submit(request(1)), runtime.submit(request(2))
        # An end starts no thread: the probe of the pending calls watches it.
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError):
            self.assertTrue(first.cancel())
        process.send(
            wire.DoneEvent(
                first.request_id, wire.FinishReason.CANCELLED, 2, 0, 0, 0, 10, ()
            )
        )
        self.assertEqual(first.result(1).reason, wire.FinishReason.CANCELLED)
        send_success(process, second)
        self.assertEqual(second.result(1).completion_tokens, 3)

        # Even a loop still answering status must acknowledge the stop, and
        # by its deadline: the probe's next round would come 30 s later.
        lost = runtime.submit(request(3))
        self.assertTrue(lost.stop())
        with mock.patch.object(supervision, "LIVENESS_INTERVAL_SECONDS", 30.0):
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "acknowledge"):
                lost.result(2)
        self.assertEqual(runtime.pending_count, 0)

        # A deadline that passes while the probe waits for a status answer
        # fails the engine when the answer comes, not a round later.
        self.assertTrue(runtime.wait_ready(2))
        process = factory.processes[1]
        answering.clear()
        lost = runtime.submit(request(4))
        status = process.stdin.wait_for(wire.StatusRequestFrame)[0]
        self.assertTrue(lost.stop())
        with mock.patch.object(supervision, "LIVENESS_INTERVAL_SECONDS", 30.0):
            with self.assertRaises(TimeoutError):
                lost.result(0.25)
            answer_status(process, status)
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "acknowledge"):
                lost.result(1)

    @fast_liveness_probe
    def test_liveness_probe_fails_a_generation_whose_loop_stops_answering(self):
        alive = threading.Event()
        alive.set()

        def handler(process, message):
            if isinstance(message, wire.StatusRequestFrame) and alive.is_set():
                answer_status(process, message)

        factory = FakeFactory(handler)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        call = runtime.submit(request(1))
        # The reader thread keeps taking writes; only the loop stops.
        factory.processes[0].stdin.wait_for(wire.StatusRequestFrame, count=2)
        self.assertFalse(call.done)
        alive.clear()
        with self.assertRaisesRegex(
            engine_runtime.EngineUnhealthy, "did not answer status"
        ):
            call.result(2.0)
        self.assertFalse(runtime.ready)

    @fast_liveness_probe
    def test_liveness_probe_runs_only_while_calls_are_pending(self):
        def handler(process, message):
            if isinstance(message, wire.StatusRequestFrame):
                answer_status(process, message)

        factory = FakeFactory(handler)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        time.sleep(0.3)
        self.assertEqual(process.stdin.messages(wire.StatusRequestFrame), [])
        call = runtime.submit(request(1))
        process.stdin.wait_for(wire.StatusRequestFrame, count=2, timeout=0.5)
        send_success(process, call)
        call.result(1.0)
        # A probe that saw the call pending may still be writing.
        time.sleep(0.1)
        probes = len(process.stdin.messages(wire.StatusRequestFrame))
        time.sleep(0.3)
        self.assertEqual(len(process.stdin.messages(wire.StatusRequestFrame)), probes)
        self.assertTrue(runtime.ready)

    def test_status_with_correlation_zero_is_protocol_fatal(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        call = runtime.submit(request(10))
        factory.processes[0].send(wire.StatusJsonEvent(0, READY_STATUS))
        with self.assertRaisesRegex(
            engine_runtime.ProtocolFatal, "unknown correlation 0"
        ):
            call.result(1.0)
        self.assertFalse(runtime.ready)

    def test_request_failures_are_scoped(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        process = factory.processes[0]
        request_error = runtime.submit(request(50))
        healthy = runtime.submit(request(70))

        process.send(
            wire.ErrorEvent(
                wire.FailureClass.REQUEST_ERROR,
                request_error.request_id,
                True,
                b"deadline_exceeded",
                b"request deadline expired",
            )
        )
        send_success(process, healthy)

        with self.assertRaises(engine_runtime.RequestFailed) as caught:
            request_error.result(1.0)
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.code, b"deadline_exceeded")
        self.assertEqual(healthy.result(1.0).completion_tokens, 3)
        self.assertTrue(runtime.ready)

    def test_unhealthy_fatal_and_eof_fail_all_then_restart_on_wait_ready(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)

        def relaunch():
            # A failed engine refuses new work and starts nothing by itself.
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "not ready"):
                runtime.submit(request(1))
            launched = len(factory.processes)
            self.assertTrue(runtime.wait_ready(1))
            self.assertEqual(len(factory.processes), launched + 1)

        first = factory.processes[0]
        first_calls = (runtime.submit(request(80)), runtime.submit(request(90)))
        first.send(
            wire.ErrorEvent(
                wire.FailureClass.ENGINE_UNHEALTHY,
                0,
                False,
                b"gpu_fault",
                b"Metal command buffer failed",
            )
        )
        for call in first_calls:
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                call.result(1.0)
        self.assertFalse(runtime.ready)
        self.assertEqual(len(factory.processes), 1)

        relaunch()
        after_unhealthy = runtime.submit(request(100))
        second = factory.processes[1]
        self.assertEqual(runtime.restart_count, 1)
        self.assertEqual(len(factory.processes), 2)
        second.send(
            wire.ErrorEvent(
                wire.FailureClass.PROTOCOL_FATAL,
                0,
                False,
                b"bad_frame",
                b"stream cannot be trusted",
            )
        )
        with self.assertRaises(engine_runtime.ProtocolFatal):
            after_unhealthy.result(1.0)

        relaunch()
        after_fatal = runtime.submit(request(110))
        third = factory.processes[2]
        self.assertEqual(runtime.restart_count, 2)
        third.close_stdout()
        with self.assertRaises(engine_runtime.EngineUnhealthy):
            after_fatal.result(1.0)

        relaunch()
        after_eof = runtime.submit(request(120))
        fourth = factory.processes[3]
        self.assertEqual(runtime.restart_count, 3)
        send_success(fourth, after_eof)
        self.assertEqual(after_eof.result(1.0).completion_tokens, 3)

    def test_engine_failure_listener_runs_before_calls_end_with_served_seconds(
        self,
    ):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        order = []
        completed = threading.Event()
        runtime.on_engine_failure = lambda error, served, *_: order.append(
            ("listener", str(error), served)
        )

        def complete(_call):
            order.append(("complete",))
            completed.set()

        call = runtime.submit(request(10), on_complete=complete)
        factory.processes[0].close_stdout()
        with self.assertRaises(engine_runtime.EngineUnhealthy):
            call.result(1.0)
        self.assertTrue(completed.wait(1.0))
        self.assertEqual(len(order), 2)
        kind, message, served = order[0]
        self.assertEqual((kind, message), ("listener", "native protocol reached EOF"))
        self.assertGreaterEqual(served, 0)
        self.assertEqual(order[1], ("complete",))
        # close() is not an engine failure.
        self.assertTrue(runtime.wait_ready(1))
        runtime.close()
        self.assertEqual(len(order), 2)

    def test_a_relaunch_serving_less_context_is_served(self):
        """What the runtime serves follows the latest engine's Ready, kept
        while the next relaunches; the relaunch command asks for the first
        engine's context."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        self.assertEqual(runtime.capabilities, READY)
        smaller = dataclasses.replace(READY, max_context_tokens=65_536)
        factory.initial_output = native_peer.serialize_event(smaller)
        with mock.patch.object(runtime._crash_trace, "dump"):
            factory.processes[0].kill()
            self.assertTrue(runtime.wait_ready(1))
            self.assertEqual(runtime.capabilities, smaller)
            factory.initial_output = b""
            factory.processes[1].kill()
            # Kept while the next engine starts.
            self.assertEqual(runtime.capabilities, smaller)
        self.assertEqual(runtime._first_ready, READY)

    def test_the_first_engines_warming_is_heard_before_its_ready(self):
        """The server's start learns that its engine holds its weights and
        warms up, and each step of its warm-up that ends; a relaunched
        engine's warm-up is a recovery and is not reported."""
        warming = (wire.WarmingEvent(0, 9), wire.WarmingEvent(1, 9))
        factory = FakeFactory(
            initial_output=b"".join(map(native_peer.serialize_event, warming))
            + native_peer.serialize_event(READY)
        )
        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)
        heard = []
        runtime.on_warming = lambda event: heard.append((event, runtime.ready))
        self.assertTrue(runtime.wait_ready(1))
        self.assertEqual(heard, [(event, False) for event in warming])
        with mock.patch.object(runtime._crash_trace, "dump"):
            factory.processes[0].kill()
            self.assertTrue(runtime.wait_ready(1))
        self.assertEqual(len(factory.processes), 2)
        self.assertEqual(heard, [(event, False) for event in warming])

    def test_engines_after_the_first_ready_run_the_relaunch_command(self):
        # Engines started before any was Ready run the command, and every one
        # after it the relaunch command of that first engine's ReadyEvent.
        factory = FakeFactory(initial_output=b"")
        commands = []

        def spawn(command, **_options):
            commands.append(command)
            process = factory()
            if factory.initial_output == b"":
                # It ends before its Ready.
                process.close_stdout()
            return process

        runtime = engine_runtime.MultiplexedRuntime(
            ("splash", "serve-native"),
            relaunch_command=lambda first: (
                "splash",
                "serve-native",
                str(first.max_context_tokens),
            ),
        )
        self.addCleanup(runtime.close)
        with (
            mock.patch.object(engine_runtime.subprocess, "Popen", side_effect=spawn),
            mock.patch.object(runtime._crash_trace, "dump"),
        ):
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "reached EOF"):
                runtime.wait_ready(1)
            factory.initial_output = None
            self.assertTrue(runtime.wait_ready(1))
            factory.processes[-1].kill()
            self.assertTrue(runtime.wait_ready(1))
            factory.processes[-1].kill()
            self.assertTrue(runtime.wait_ready(1))
        self.assertEqual(
            commands,
            [("splash", "serve-native")] * 2
            + [("splash", "serve-native", str(READY.max_context_tokens))] * 2,
        )

    def test_a_relaunch_should_be_ready_a_start_after_its_spawn(self):
        # An engine's start runs from its spawn to Ready. A relaunch spawns
        # once the engine before has exited and should take as long as the
        # latest start.
        factory = FakeFactory(initial_output=b"")
        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)

        with ThreadPoolExecutor(max_workers=1) as executor:
            started = time.monotonic()
            ready = executor.submit(runtime.wait_ready, 1.0)
            self.assertIsNone(runtime.last_start_seconds)
            wait_until(lambda: runtime.spawned_at is not None)
            time.sleep(0.3)
            factory.processes[0].send(READY)
            self.assertTrue(ready.result(1.0))
            elapsed = time.monotonic() - started
        first_start = runtime.last_start_seconds
        self.assertGreaterEqual(first_start, 0.3)
        self.assertLessEqual(first_start, elapsed)
        self.assertIsNone(runtime.spawned_at)

        # The engine fails and ignores SIGTERM; killed past the shutdown
        # grace, by the failure's fallback and by the relaunch, it exits only
        # when the test lets it, as one slow to give its memory back. Until
        # then no relaunch spawns beside it.
        old = factory.processes[0]
        killed = []
        with (
            mock.patch.object(old, "terminate"),
            mock.patch.object(
                old, "kill", side_effect=lambda: killed.append(time.monotonic())
            ),
            mock.patch.object(
                runtime,
                "_thresholds",
                dataclasses.replace(runtime._thresholds, stop_grace=0.3),
            ),
            mock.patch.object(runtime._crash_trace, "dump"),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            failed = time.monotonic()
            old.close_stdout()
            wait_until(lambda: not runtime.ready)
            relaunch = executor.submit(runtime.wait_ready, 2.0)
            wait_until(lambda: len(killed) == 2)
            self.assertGreaterEqual(killed[0], failed + 0.3)
            self.assertIsNone(runtime.spawned_at)
            self.assertEqual(len(factory.processes), 1)
            exited = time.monotonic()
            FakeProcess.kill(old)
            wait_until(lambda: len(factory.processes) == 2)
            spawned = runtime.spawned_at
            self.assertGreaterEqual(spawned, exited)
            self.assertLessEqual(spawned, time.monotonic())
            factory.processes[1].send(READY)
            self.assertTrue(relaunch.result(2.0))
            self.assertIsNone(runtime.spawned_at)
            # That start was faster, and the next relaunch expects it.
            self.assertLess(runtime.last_start_seconds, first_start)
            factory.processes[1].kill()
            relaunch = executor.submit(runtime.wait_ready, 2.0)
            wait_until(lambda: len(factory.processes) == 3)
            self.assertLess(
                runtime.spawned_at + runtime.last_start_seconds,
                time.monotonic() + first_start / 2,
            )
            factory.processes[2].send(READY)
            self.assertTrue(relaunch.result(2.0))

    def test_unanswered_status_with_fail_unanswered_fails_only_its_generation(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        failures = []
        runtime.on_engine_failure = lambda error, *_: failures.append(error)

        with self.assertRaises(TimeoutError):
            runtime.status(timeout=0.05)
        self.assertTrue(runtime.ready)
        self.assertEqual(failures, [])

        with self.assertRaises(TimeoutError):
            runtime.status(timeout=0.05, fail_unanswered=True)
        self.assertFalse(runtime.ready)
        (failure,) = failures
        self.assertIsInstance(failure, engine_runtime.EngineUnhealthy)
        self.assertEqual(
            str(failure), "native loop did not answer status within 0.05 s"
        )
        self.assertTrue(runtime.wait_ready(1))
        self.assertEqual(len(failures), 1)

        # A request whose engine fails before it expires ends with that
        # failure and never fails the next engine.
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(runtime.status, 0.5, fail_unanswered=True)
            factory.processes[1].stdin.wait_for(wire.StatusRequestFrame)
            factory.processes[1].kill()
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "SIGKILL"):
                pending.result(1)
        self.assertTrue(runtime.wait_ready(1))
        self.assertEqual(
            [str(failure) for failure in failures[1:]],
            ["the engine was killed by SIGKILL, likely because memory ran out"],
        )
        self.assertTrue(runtime.ready)

    def test_invalidation_before_registration_returns_the_admission_slot(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, pending_limit=1, eager_start=True
        )
        self.addCleanup(runtime.close)
        serialize = wire.serialize_message

        def serialize_then_fail(message):
            encoded = serialize(message)
            runtime._fail_generation(
                runtime._generation,
                engine_runtime.EngineUnhealthy("lost after admission"),
            )
            return encoded

        with mock.patch.object(wire, "serialize_message", serialize_then_fail):
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                runtime.submit(request(125))
        self.assertEqual(runtime.pending_count, 0)
        self.assertEqual(runtime._admission_slots._value, runtime.pending_limit)

        self.assertTrue(runtime.wait_ready(1))
        replacement = runtime.submit(request(126))
        self.assertEqual(runtime.restart_count, 1)
        send_success(factory.processes[1], replacement)
        self.assertEqual(replacement.result(1.0).completion_tokens, 3)

    def test_eof_restarts_and_close_is_terminal(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        call = runtime.submit(request(130))
        factory.processes[0].close_stdout()
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "reached EOF"):
            call.result(1.0)
        self.assertTrue(runtime.wait_ready(1))
        replacement = runtime.submit(request(140))
        self.assertEqual(runtime.restart_count, 1)
        send_success(factory.processes[1], replacement)
        replacement.result(1.0)
        runtime.close()
        runtime.close()
        with self.assertRaises(engine_runtime.RuntimeClosed):
            runtime.submit(request(150))

    def test_an_engines_failure_says_how_it_ended(self):
        """An engine's output ends as it exits: its failure says how it
        ended, by the signal or its exit status, to the failure listener after
        Ready and from wait_ready before it, whence the console, the serve
        record and the app take it."""
        ready = (
            f"sys.stdout.buffer.write(n.serialize_event({READY_SOURCE})); "
            "sys.stdout.buffer.flush(); "
        )
        killed = "the engine was killed by SIGKILL, likely because memory ran out"
        for start, end, message in (
            (ready, "os.kill(os.getpid(), signal.SIGKILL)", killed),
            (
                ready,
                "os.kill(os.getpid(), signal.SIGSEGV)",
                "the engine crashed with SIGSEGV",
            ),
            (ready, "os._exit(3)", "the engine exited with status 3"),
            ("", "os.kill(os.getpid(), signal.SIGKILL)", killed),
        ):
            engine = (
                "import os, signal, sys; from dev.tests import native_peer as n; "
                "from server import protocol as w; " + start + end
            )

            def spawn(engine=engine):
                process = subprocess.Popen(
                    (sys.executable, "-c", engine),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    bufsize=0,
                )
                self.addCleanup(process.stdout.close)
                return process

            with self.subTest(ready=bool(start), end=end):
                runtime = engine_runtime.MultiplexedRuntime(process_factory=spawn)
                self.addCleanup(runtime.close)
                failed = threading.Event()
                failures = []
                runtime.on_engine_failure = lambda error, *_: (
                    failures.append(str(error)),
                    failed.set(),
                )
                if start:
                    runtime.wait_ready(10)
                    self.assertTrue(failed.wait(10))
                    self.assertEqual(failures, [message])
                else:
                    with self.assertRaises(engine_runtime.EngineUnhealthy) as ended:
                        runtime.wait_ready(10)
                    self.assertEqual(str(ended.exception), message)

    def test_failed_call_releases_its_request_when_the_caller_drops_it(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)

        class MaskProvider:
            """What the call keeps of its request."""

            def __call__(self, _event):
                return None

        provider = MaskProvider()
        released = weakref.ref(provider)
        call = runtime.submit(
            request(
                160,
                constraint=wire.ConstraintMode.TOKEN_MASK,
                mask_provider=provider,
            )
        )
        del provider
        factory.processes[0].close_stdout()

        def finalize(call):
            # The frontend finalizer raises the failure and returns. Whatever
            # the runtime keeps of that failure must not keep the call, and
            # with it what the call keeps of its request, alive.
            try:
                call.result(1.0)
            except engine_runtime.EngineUnhealthy as failure:
                return str(failure)
            return None

        self.assertIn("reached EOF", finalize(call))
        # The reader thread hands out the terminal before it has finished
        # tearing the generation down; wait for it so only kept state is left.
        runtime._reader_thread.join(1.0)
        del call
        self.assertIsNone(released())

    def test_fatal_generation_writes_replay_trace_when_enabled(self):
        factory = FakeFactory()
        with (
            TemporaryDirectory() as temporary,
            mock.patch.dict(os.environ, {"SPLASH_CRASH_TRACE": "1"}),
            mock.patch.object(
                crash_trace,
                "DEFAULT_TRACE_DIRECTORY",
                Path(temporary),
            ),
        ):
            runtime = engine_runtime.MultiplexedRuntime(
                command=("fake-native", "serve-native"),
                process_factory=factory,
                eager_start=True,
            )
            call = runtime.submit(request(130))
            factory.processes[0].close_stdout()
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "reached EOF"):
                call.result(1.0)
            path = runtime.last_crash_trace
            self.assertIsNotNone(path)
            self.assertTrue(Path(path).is_file())
            runtime.close()

    def test_a_start_that_fails_leaves_the_crash_trace_of_the_engine_before(self):
        """A start that fails was sent nothing, writes waiting for Ready, so
        it writes no trace: relaunches the host refuses memory, retried
        without limit, leave the trace of the crash before them, which the
        ring would otherwise drop for the newest four."""
        factory = FakeFactory()
        refused = wire.StartFailedEvent(
            wire.StartFailureKind.HOST_MEMORY,
            wire.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            0,
            b"not enough free memory to start",
        )
        with (
            TemporaryDirectory() as temporary,
            mock.patch.dict(os.environ, {"SPLASH_CRASH_TRACE": "1"}),
            mock.patch.object(crash_trace, "DEFAULT_TRACE_DIRECTORY", Path(temporary)),
        ):
            runtime = engine_runtime.MultiplexedRuntime(
                command=("fake-native", "serve-native"),
                process_factory=factory,
                eager_start=True,
            )
            self.addCleanup(runtime.close)
            call = runtime.submit(request(130))
            factory.initial_output = native_peer.serialize_event(refused)
            factory.processes[0].kill()
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                call.result(1.0)
            crash = runtime.last_crash_trace
            for _ in range(crash_trace.MAX_TRACE_FILES):
                with self.assertRaises(engine_runtime.EngineStartFailed):
                    runtime.wait_ready(1)
            self.assertEqual(runtime.last_crash_trace, crash)
            self.assertEqual(list(Path(temporary).iterdir()), [Path(crash)])

    def test_a_crash_trace_not_written_still_ends_the_generation(self):
        factory = FakeFactory()
        failures = []
        with (
            TemporaryDirectory() as temporary,
            mock.patch.dict(os.environ, {"SPLASH_CRASH_TRACE": "1"}),
            mock.patch.object(crash_trace, "DEFAULT_TRACE_DIRECTORY", Path(temporary)),
            mock.patch.object(crash_trace.base64, "b64encode", side_effect=MemoryError),
        ):
            runtime = engine_runtime.MultiplexedRuntime(
                command=("fake-native", "serve-native"),
                process_factory=factory,
                pending_limit=1,
                eager_start=True,
            )
            runtime.on_engine_failure = lambda error, *_: failures.append(str(error))
            call = runtime.submit(request(160))
            factory.processes[0].close_stdout()
            with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "reached EOF"):
                call.result(1.0)
            runtime._reader_thread.join(1.0)
            self.assertEqual(failures, ["native protocol reached EOF"])
            self.assertIsNone(runtime.last_crash_trace)
            self.assertIsNotNone(factory.processes[0].poll())
            self.assertTrue(runtime._admission_slots.acquire(blocking=False))
            runtime._admission_slots.release()
            runtime.close()

    def test_close_callback_can_reenter_without_process_lock_deadlock(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        callback_finished = threading.Event()
        callback_error = []

        def completed(_call):
            try:
                runtime.submit(request(151))
            except engine_runtime.RuntimeClosed:
                callback_finished.set()
            except BaseException as error:
                callback_error.append(error)
                callback_finished.set()

        call = runtime.submit(request(150), on_complete=completed)
        closing = threading.Thread(target=runtime.close)
        closing.start()
        closing.join(1.0)
        self.assertFalse(closing.is_alive(), "close deadlocked in completion callback")
        self.assertTrue(callback_finished.is_set())
        self.assertEqual(callback_error, [])
        with self.assertRaises(engine_runtime.RuntimeClosed):
            call.result(1.0)

    def test_startup_accepts_only_binary_ready_event(self):
        invalid_header = b"ready text line\n".ljust(wire.FRAME_HEADER_BYTES, b"\0")
        factory = FakeFactory(initial_output=invalid_header)
        with self.assertRaises(engine_runtime.ProtocolFatal):
            engine_runtime.MultiplexedRuntime(
                process_factory=factory,
                startup_timeout=0.2,
                eager_start=True,
            )
        self.assertIsNotNone(factory.processes[0].poll())

    def test_startup_ends_with_the_failure_its_engine_reports(self):
        message = (
            "--max-context 1000000 exceeds the 790521 tokens the model and "
            "this Mac's memory allow; omit it or pass at most 790521"
        )
        event = wire.StartFailedEvent(
            wire.StartFailureKind.CONTEXT_BUDGET,
            wire.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            790_521,
            message.encode(),
        )
        factory = FakeFactory(initial_output=native_peer.serialize_event(event))
        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)
        failures = []
        runtime.on_engine_failure = lambda error, *_: failures.append(error)
        with mock.patch.object(runtime._crash_trace, "dump"):
            with self.assertRaises(engine_runtime.EngineStartFailed) as caught:
                runtime.wait_ready(1)
            self.assertEqual(str(caught.exception), message)
            self.assertEqual(caught.exception.event, event)
            self.assertEqual(caught.exception.code, "start_failed")
            # The engine is stopped; it never served, so on_engine_failure
            # hears nothing.
            factory.processes[0].wait(1)
            self.assertFalse(runtime.ready)
            self.assertEqual(failures, [])
            # A failed start does not keep the next one from starting.
            factory.initial_output = None
            self.assertTrue(runtime.wait_ready(1))
        self.assertEqual(len(factory.processes), 2)

    def test_a_start_failure_after_ready_breaks_the_protocol(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        call = runtime.submit(request(10))
        factory.processes[0].send(
            wire.StartFailedEvent(
                wire.StartFailureKind.HOST_MEMORY,
                wire.ShortfallBound.DEVICE_MEMORY,
                0,
                0,
                0,
                b"late",
            )
        )
        with self.assertRaisesRegex(engine_runtime.ProtocolFatal, "after ReadyEvent"):
            call.result(1.0)

    def test_an_engine_failure_keeps_the_engines_code(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        call = runtime.submit(request(10))
        factory.processes[0].send(
            wire.ErrorEvent(
                wire.FailureClass.ENGINE_UNHEALTHY,
                0,
                False,
                b"metal_execution_failed",
                b"Metal command 4 failed",
            )
        )
        with self.assertRaises(engine_runtime.EngineUnhealthy) as caught:
            call.result(1.0)
        self.assertEqual(caught.exception.code, "metal_execution_failed")
        self.assertEqual(caught.exception.restate().code, "metal_execution_failed")

    def test_only_a_missing_executable_is_a_launch_failure(self):
        for error, kind in (
            (FileNotFoundError(2, "No such file"), engine_runtime.EngineLaunchFailed),
            (OSError(12, "Cannot allocate memory"), engine_runtime.EngineUnhealthy),
        ):
            with self.subTest(error=error):
                runtime = engine_runtime.MultiplexedRuntime(("splash",))
                self.addCleanup(runtime.close)
                with (
                    mock.patch.object(
                        engine_runtime.subprocess, "Popen", side_effect=error
                    ),
                    self.assertRaises(engine_runtime.EngineUnhealthy) as caught,
                ):
                    runtime.wait_ready(1)
                self.assertIs(type(caught.exception), kind)

    def test_an_engine_starts_while_the_servers_stderr_stops_draining(self):
        # The engine writes a line at each request's first token, on its loop.
        # Here it writes 160 KB before its Ready: on a server stderr that
        # nobody reads, a pipe of 64 KiB, they would block it before Ready.
        engine = (
            "import sys; from dev.tests import native_peer as n; "
            "from server import protocol as w; "
            "sys.stderr.write(('x' * 79 + '\\n') * 2000); sys.stderr.flush(); "
            f"sys.stdout.buffer.write(n.serialize_event({READY_SOURCE})); "
            "sys.stdout.buffer.flush(); sys.stdin.buffer.read()"
        )
        server = "\n".join(
            (
                "import sys",
                "from server import runtime",
                "native = runtime.MultiplexedRuntime(",
                f"    (sys.executable, '-c', {engine!r}), pending_limit=1",
                ")",
                "try:",
                "    print(native.wait_ready(5), flush=True)",
                "except Exception as error:",
                "    print(type(error).__name__, flush=True)",
                "native.close()",
            )
        )
        unread, stderr = os.pipe()
        self.addCleanup(os.close, unread)
        try:
            child = subprocess.Popen(
                [sys.executable, "-u", "-c", server],
                cwd=Path(engine_runtime.__file__).resolve().parents[1],
                stdout=subprocess.PIPE,
                stderr=stderr,
                text=True,
            )
        finally:
            os.close(stderr)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.addCleanup(child.stdout.close)
        self.assertTrue(select.select([child.stdout], [], [], 10)[0])
        self.assertEqual(child.stdout.readline(), "True\n")

    def test_an_engines_last_lines_come_before_its_failure(self):
        # An engine says on stderr why it failed as it exits, and what it
        # saved as it stops once the server fails it. A stop signal only ends
        # its loop (main.mm): these take SIGTERM only where they wait for it.
        # The first two end their stdout, which fails them, 0.3 s before their
        # line: after Ready, which the failure listener reports, or before,
        # which wait_ready raises. The third sends Ready, then bytes that start
        # no frame, for which the server fails it.
        cause = "error: native transport stopped after an engine failure (test)"
        ready = (
            f"sys.stdout.buffer.write(n.serialize_event({READY_SOURCE})); "
            "sys.stdout.buffer.flush(); "
        )
        fails = (
            "os.close(1); time.sleep(0.3); "
            f"sys.stderr.write({cause!r} + '\\n'); sys.stderr.flush(); "
            "os._exit(1)"
        )
        stops = (
            "sys.stdout.buffer.write(b'\\xff' * 64); sys.stdout.buffer.flush(); "
            "signal.sigwait({signal.SIGTERM}); "
            "sys.stderr.write('Stopped\\n'); sys.stderr.flush(); "
            "os._exit(0)"
        )
        for case, body, line in (
            ("failed after Ready", ready + fails, cause),
            ("failed before Ready", fails, cause),
            ("failed by the server", ready + stops, "Stopped"),
        ):
            engine = (
                "import os, signal, sys, time; "
                "from dev.tests import native_peer as n; "
                "from server import protocol as w; "
                "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM}); " + body
            )
            server = "\n".join(
                (
                    "import sys, threading",
                    "from server import diagnostics, runtime",
                    "reported = threading.Event()",
                    "def failed(*_failure):",
                    "    diagnostics.print_status('Engine failed', error=True)",
                    "    reported.set()",
                    "native = runtime.MultiplexedRuntime(",
                    f"    (sys.executable, '-c', {engine!r}), pending_limit=1",
                    ")",
                    "native.on_engine_failure = failed",
                    "try:",
                    "    native.wait_ready(10)",
                    "    reported.wait(10)",
                    "except runtime.EngineUnhealthy:",
                    "    failed()",
                    "native.close()",
                )
            )
            with self.subTest(case=case):
                result = subprocess.run(
                    [sys.executable, "-c", server],
                    cwd=Path(engine_runtime.__file__).resolve().parents[1],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                lines = result.stderr.splitlines()
                self.assertEqual(len(lines), 2, result.stderr)
                self.assertEqual(lines[0], line)
                self.assertRegex(lines[1], r"^\d{2}:\d{2}:\d{2} Engine failed$")

    def test_a_hung_engines_failure_waits_for_nothing_and_its_report_1_s(self):
        # The server fails an engine whose loop hangs: it sends bytes that
        # start no frame for its request, ignores SIGTERM, keeps its stderr
        # open and says why 0.5 s later. The request's terminal and the
        # failure listener, which schedules the restart (backend._failed),
        # come at once; the report, printed then, is written after the
        # engine's line, once the console's second has passed.
        cause = "error: the loop stopped answering (test)"
        engine = "\n".join(
            (
                "import os, signal, sys, time",
                "from dev.tests import native_peer as n",
                "from server import protocol as w",
                "signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})",
                f"sys.stdout.buffer.write(n.serialize_event({READY_SOURCE}))",
                "sys.stdout.buffer.flush()",
                "frames = n.ClientFrameReader()",
                "while data := os.read(0, 65536):",
                "    if any(isinstance(m, w.RequestFrame) for m, _ in frames.feed(data)):",
                "        break",
                "sys.stdout.buffer.write(b'\\xff' * 64)",
                "sys.stdout.buffer.flush()",
                "time.sleep(0.5)",
                f"sys.stderr.write({cause!r} + '\\n')",
                "sys.stderr.flush()",
                "time.sleep(30)",
            )
        )
        server = "\n".join(
            (
                "import sys, time",
                "from dev.tests import native_peer as n",
                "from server import diagnostics, runtime",
                "from server import protocol as w",
                "heard = []",
                "def failed(*_failure):",
                "    heard.append(time.monotonic())",
                "    diagnostics.print_status('Engine failed', error=True)",
                "native = runtime.MultiplexedRuntime(",
                f"    (sys.executable, '-c', {engine!r}), pending_limit=1",
                ")",
                "native.on_engine_failure = failed",
                "native.wait_ready(10)",
                "frame = n.request_frame(",
                "    request_id=0, absolute_deadline_unix_micros=0,",
                "    remaining_deadline_micros=0,",
                ")",
                "sent = time.monotonic()",
                "call = native.submit(runtime.GenerationRequest(",
                "    frame, sent + 30, None, w.request_fingerprint(frame)",
                "))",
                "try:",
                "    call.result(10)",
                "except runtime.EngineRuntimeError:",
                "    ended = time.monotonic()",
                "written = diagnostics.flush_console(5)",
                "reported = time.monotonic()",
                "native.kill()",
                "native.close()",
                "print(ended - sent, heard[0] - sent, reported - sent, written)",
            )
        )
        result = subprocess.run(
            [sys.executable, "-c", server],
            cwd=Path(engine_runtime.__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        ended, heard, reported, written = result.stdout.split()
        self.assertLess(float(ended), 0.8, result.stderr)
        self.assertLess(float(heard), 0.8, result.stderr)
        self.assertLess(float(reported), 3.0, result.stderr)
        self.assertEqual(written, "True")
        lines = result.stderr.splitlines()
        self.assertEqual(len(lines), 2, result.stderr)
        self.assertEqual(lines[0], cause)
        self.assertRegex(lines[1], r"^\d{2}:\d{2}:\d{2} Engine failed$")

    def test_the_failure_listener_hears_which_requests_had_started(self):
        """The fingerprints of the started requests reach the listener with
        the engine's exit status; a queued request was in no command."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        heard = []
        runtime.on_engine_failure = lambda *failure: heard.append(failure)
        started = request(10, prompt_tokens=(1, 2))
        queued = request(20, prompt_tokens=(3, 4))
        call = runtime.submit(started)
        runtime.submit(queued)
        engine = factory.processes[0]
        engine.send(wire.StartEvent(call.request_id, 0, 0))
        wait = time.monotonic() + 1
        while not call.started:
            self.assertLess(time.monotonic(), wait)
            time.sleep(0.005)
        with mock.patch.object(runtime._crash_trace, "dump"):
            engine.kill()
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                call.result(1.0)
        [(error, _served, fingerprints, exit_status)] = heard
        self.assertEqual(fingerprints, frozenset({started.fingerprint}))
        self.assertNotIn(queued.fingerprint, fingerprints)
        self.assertEqual(exit_status(), -9)

    def test_startup_refuses_other_events_before_ready(self):
        for event in (
            wire.ErrorEvent(
                wire.FailureClass.ENGINE_UNHEALTHY, 0, False, b"gpu_fault", b"x"
            ),
            wire.ErrorEvent(
                wire.FailureClass.PROTOCOL_FATAL, 0, False, b"bad_frame", b"x"
            ),
            wire.StatusJsonEvent(1, b"{}"),
        ):
            with self.subTest(event=event):
                factory = FakeFactory(initial_output=native_peer.serialize_event(event))
                runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
                self.addCleanup(runtime.close)
                with self.assertRaisesRegex(
                    engine_runtime.ProtocolFatal, "before ReadyEvent"
                ):
                    runtime.wait_ready(1)

    def test_concurrent_waiters_share_one_failed_startup(self):
        factory = FakeFactory(initial_output=b"")
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory,
            startup_timeout=0.2,
        )
        self.addCleanup(runtime.close)
        barrier = threading.Barrier(4)

        def wait_ready(_index):
            barrier.wait()
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                runtime.wait_ready()

        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(wait_ready, range(4)))
        elapsed = time.monotonic() - started
        self.assertEqual(len(factory.processes), 1)
        self.assertLess(elapsed, 0.5)

    def test_close_interrupts_an_in_progress_startup(self):
        factory = FakeFactory(initial_output=b"")
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory,
            startup_timeout=10.0,
        )
        failure = []

        def start():
            try:
                runtime.wait_ready()
            except BaseException as error:
                failure.append(error)

        thread = threading.Thread(target=start)
        thread.start()
        deadline = time.monotonic() + 1.0
        while not factory.processes and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertEqual(len(factory.processes), 1)
        started = time.monotonic()
        runtime.close()
        elapsed = time.monotonic() - started
        thread.join(1.0)
        self.assertFalse(thread.is_alive())
        self.assertLess(elapsed, 0.5)
        self.assertEqual(len(failure), 1)
        self.assertIsInstance(failure[0], engine_runtime.RuntimeClosed)
        self.assertIsNotNone(factory.processes[0].poll())

    def test_stop_process_kills_an_engine_that_ignores_sigterm(self):
        class StubbornProcess(FakeProcess):
            def terminate(self):
                pass  # stuck in a GPU command; SIGTERM is never acted on

        process = StubbornProcess(1)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=FakeFactory(),
            startup_timeout=10.0,
        )
        try:
            with mock.patch.object(
                runtime,
                "_thresholds",
                dataclasses.replace(runtime._thresholds, stop_grace=0.05),
            ):
                started = time.monotonic()
                runtime._stop_process(process, None)
            self.assertEqual(process.poll(), -9)
            self.assertLess(time.monotonic() - started, 2.0)
        finally:
            runtime.close()

    def test_kill_ends_a_close_waiting_for_engine_teardown(self):
        waiting = threading.Event()

        class SlowTeardown(FakeProcess):
            def terminate(self):
                pass  # Still exiting gracefully; SIGTERM only asked it to.

            def wait(self, timeout=None):
                waiting.set()
                return super().wait(timeout)

        process = SlowTeardown(1000)
        self.addCleanup(process.kill)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=lambda: process, eager_start=True
        )
        closing = threading.Thread(target=runtime.close)
        closing.start()
        self.assertTrue(waiting.wait(1.0))
        runtime.kill()
        closing.join(1.0)
        self.assertFalse(closing.is_alive())
        self.assertEqual(process.poll(), -9)

    def test_kill_fallback_ends_an_engine_that_survives_terminate(self):
        class StubbornProcess(FakeProcess):
            def terminate(self):
                pass

        process = StubbornProcess(1)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=FakeFactory(),
            startup_timeout=10.0,
        )
        try:
            with mock.patch.object(
                runtime,
                "_thresholds",
                dataclasses.replace(runtime._thresholds, stop_grace=0.05),
            ):
                runtime._arm_kill_fallback(process)
            deadline = time.monotonic() + 2.0
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertEqual(process.poll(), -9)
        finally:
            runtime.close()

    def test_kill_timer_failure_still_notifies_and_ends_calls(self):
        for phase in ("create", "start"):
            with self.subTest(phase=phase):
                old = StuckEngine(exit_after=0)
                factory = engine_factory(old)
                runtime = engine_runtime.MultiplexedRuntime(
                    process_factory=factory, pending_limit=1, eager_start=True
                )
                self.addCleanup(runtime.close)
                self.addCleanup(old.release)
                failed = mock.Mock()
                runtime.on_engine_failure = failed
                call = runtime.submit(request(1))
                with mock.patch.object(threading, "Timer") as timer:
                    step = timer if phase == "create" else timer.return_value.start
                    step.side_effect = RuntimeError("can't start new thread")
                    runtime._fail_generation(
                        call.generation, engine_runtime.EngineUnhealthy("engine failed")
                    )
                self.assertIsNotNone(old.poll())
                failed.assert_called_once()
                with self.assertRaisesRegex(
                    engine_runtime.EngineUnhealthy, "engine failed"
                ):
                    call.result(1.0)
                self.assertTrue(runtime.wait_ready(2.0))
                replacement = runtime.submit(request(2))
                send_success(factory.made[-1], replacement)
                self.assertEqual(replacement.result(1.0).completion_tokens, 3)

    def fail_first_engine(self, runtime, process):
        call = runtime.submit(request(1))
        process.close_stdout()
        with self.assertRaises(engine_runtime.EngineUnhealthy):
            call.result(1.0)
        self.assertFalse(runtime.ready)

    def test_relaunch_never_spawns_beside_an_engine_that_does_not_exit(self):
        patcher = thresholds(stop_grace=0.05)
        patcher.start()
        self.addCleanup(patcher.stop)
        old = StuckEngine()
        factory = engine_factory(old)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, startup_timeout=0.3, eager_start=True
        )
        self.addCleanup(runtime.close)
        self.fail_first_engine(runtime, old)

        started = time.monotonic()
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "has not exited"):
            runtime.wait_ready(2)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(len(factory.made), 1)
        self.assertTrue(runtime.exit_overdue)
        old.release()
        self.assertFalse(runtime.exit_overdue)

    def test_relaunch_spawns_only_after_the_old_engine_has_exited(self):
        patcher = thresholds(stop_grace=0.05)
        patcher.start()
        self.addCleanup(patcher.stop)
        order = []
        # It exits past a shutdown grace after its SIGKILL, before the deadline.
        old = StuckEngine(exit_after=0.3, order=order)
        factory = engine_factory(old, order)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, startup_timeout=2.0, eager_start=True
        )
        self.addCleanup(runtime.close)
        self.fail_first_engine(runtime, old)

        self.assertTrue(runtime.wait_ready(3))
        self.assertEqual(order, ["old exited", "spawn"])
        self.assertEqual(len(factory.made), 2)

    def test_stop_process_reports_whether_the_engine_exits_by_the_deadline(self):
        patcher = thresholds(stop_grace=0.05)
        patcher.start()
        self.addCleanup(patcher.stop)
        runtime = engine_runtime.MultiplexedRuntime(process_factory=FakeProcess)
        self.addCleanup(runtime.close)
        # SIGTERM ends it.
        self.assertTrue(runtime._stop_process(FakeProcess(initial_output=b""), None))

        class AlreadyReaped:
            pid = 1
            stdin = None

            def poll(self):
                return None

            def terminate(self):
                pass

            def wait(self, timeout=None):
                raise ChildProcessError("already reaped")

        self.assertTrue(runtime._stop_process(AlreadyReaped(), None))
        # It exits past its SIGKILL, before the deadline.
        self.assertTrue(
            runtime._stop_process(
                StuckEngine(exit_after=0.1), None, time.monotonic() + 1.0
            )
        )
        started = time.monotonic()
        self.assertFalse(runtime._stop_process(StuckEngine(), None, started + 0.3))
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.3)
        self.assertLess(elapsed, 1.0)
        # Without a deadline it waits a shutdown grace past the SIGKILL.
        started = time.monotonic()
        self.assertFalse(runtime._stop_process(StuckEngine(), None))
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.1)
        self.assertLess(elapsed, 0.9)

    def test_close_waits_for_the_engine_to_exit_past_its_sigkill(self):
        patcher = thresholds(stop_grace=0.2)
        patcher.start()
        self.addCleanup(patcher.stop)
        # It outlasts the shutdown grace and exits after its SIGKILL.
        old = StuckEngine(exit_after=0.15)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=engine_factory(old), startup_timeout=2.0, eager_start=True
        )
        self.assertTrue(runtime.wait_ready(2))
        runtime.close()
        self.assertIsNotNone(old.poll())

    def test_later_attempt_waits_for_the_same_old_engine_then_spawns(self):
        patcher = thresholds(stop_grace=0.05)
        patcher.start()
        self.addCleanup(patcher.stop)
        old = StuckEngine()
        factory = engine_factory(old)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, startup_timeout=0.3, eager_start=True
        )
        self.addCleanup(runtime.close)
        self.fail_first_engine(runtime, old)
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "has not exited"):
            runtime.wait_ready(2)
        self.assertEqual(len(factory.made), 1)

        old.release()
        self.assertTrue(runtime.wait_ready(2))
        self.assertEqual(len(factory.made), 2)
        self.assertIs(factory.made[0], old)
        self.assertIsNone(factory.made[1].poll())

    def test_relaunch_never_spawns_past_its_deadline(self):
        patcher = thresholds(stop_grace=1.0)
        patcher.start()
        self.addCleanup(patcher.stop)
        old = StuckEngine()
        factory = engine_factory(old)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, startup_timeout=0.3, eager_start=True
        )
        self.addCleanup(runtime.close)
        self.fail_first_engine(runtime, old)
        # No caller waits out the attempt, and the old engine exits within the
        # shutdown grace but past the attempt's deadline.
        started = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "native ready wait timed out"):
            runtime.wait_ready(0.1)
        release = threading.Timer(
            max(0.0, 0.6 - (time.monotonic() - started)), old.release
        )
        release.start()
        self.addCleanup(release.cancel)
        time.sleep(max(0.0, 0.9 - (time.monotonic() - started)))
        self.assertEqual(len(factory.made), 1)
        self.assertTrue(runtime.wait_ready(2))
        self.assertEqual(len(factory.made), 2)

    def test_wire_deadline_is_stamped_once_at_submission(self):
        wall = 1_700_000_000_000_000
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        with mock.patch.object(
            engine_runtime.time, "time_ns", return_value=wall * 1000
        ):
            call = runtime.submit(
                request(160, priority=wire.RequestPriority.FOREGROUND, deadline=1.25)
            )
            unbounded = runtime.submit(request(170, deadline=math.inf))
        first, second = factory.processes[0].stdin.wait_for(wire.RequestFrame, 2)
        self.assertEqual(first.request_id, call.request_id)
        self.assertEqual(first.priority, wire.RequestPriority.FOREGROUND)
        self.assertGreater(first.remaining_deadline_micros, 0)
        self.assertLessEqual(first.remaining_deadline_micros, 1_250_000)
        self.assertEqual(
            first.absolute_deadline_unix_micros - first.remaining_deadline_micros,
            wall,
        )
        self.assertEqual(second.request_id, unbounded.request_id)
        self.assertEqual(
            second.remaining_deadline_micros, engine_runtime._MAX_U64 - wall
        )
        self.assertEqual(second.absolute_deadline_unix_micros, engine_runtime._MAX_U64)

    def test_wire_deadline_is_never_later_than_the_servers(self):
        # Every clock read takes 5 ms of one true time. The engine reads its
        # clocks the other way round, so a cancel at the server's deadline
        # finds the engine's passed and counts a timeout.
        now = [0.0]

        def read(offset):
            now[0] += 0.005
            return offset + now[0]

        deadline = 1.0
        with (
            mock.patch.object(
                engine_runtime.time, "time_ns", lambda: int(read(1_700_000_000.0) * 1e9)
            ),
            mock.patch.object(engine_runtime.time, "monotonic", lambda: read(0.0)),
        ):
            absolute, remaining = engine_runtime._wire_deadline(deadline)
        # The server's deadline on the wall clock, in µs.
        self.assertLessEqual(absolute, (1_700_000_000.0 + deadline) * 1e6)
        self.assertLessEqual(remaining, 1_000_000)

    def test_short_wait_leaves_shared_startup_running(self):
        factory = FakeFactory(initial_output=b"")
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory,
            startup_timeout=1,
            pending_limit=2,
        )
        self.addCleanup(runtime.close)
        with ThreadPoolExecutor(max_workers=2) as executor:
            short = executor.submit(runtime.wait_ready, 0.03)
            long = executor.submit(runtime.wait_ready, 1.0)
            with self.assertRaises(TimeoutError):
                short.result(0.5)
            self.assertEqual(len(factory.processes), 1)
            process = factory.processes[0]
            self.assertIsNone(process.poll())
            process.send(READY)
            self.assertTrue(long.result(0.5))
        call = runtime.submit(request(2))
        frames = process.stdin.messages(wire.RequestFrame)
        self.assertEqual([tuple(frame.prompt_tokens) for frame in frames], [(2, 3)])
        send_success(process, call)
        call.result(0.5)
        self.assertEqual(runtime.pending_count, 0)

    def test_startup_expires_even_after_every_waiter_has_left(self):
        factory = FakeFactory(initial_output=b"")
        created = threading.Event()

        def create_process():
            process = factory()
            created.set()
            return process

        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=create_process, startup_timeout=2.0
        )
        self.addCleanup(runtime.close)
        with self.assertRaises(TimeoutError):
            runtime.wait_ready(0.01)
        self.assertTrue(created.wait(1.0))
        process = factory.processes[0]
        self.assertIsNone(process.poll())
        self.assertIsNotNone(process.wait(5.0))
        self.assertFalse(runtime.ready)

    def test_slow_process_factory_does_not_hold_a_waiter(self):
        release = threading.Event()
        factory = FakeFactory()

        def slow_factory():
            release.wait(1)
            return factory()

        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=slow_factory, startup_timeout=1
        )
        self.addCleanup(runtime.close)
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(runtime.wait_ready, 0.01)
                with self.assertRaises(TimeoutError):
                    future.result(0.5)
        finally:
            release.set()
        self.assertTrue(runtime.wait_ready(0.5))
        self.assertEqual(len(factory.processes), 1)

    def test_submit_on_a_not_ready_runtime_fails_fast_and_launches_nothing(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(process_factory=factory)
        self.addCleanup(runtime.close)
        started = time.monotonic()
        with self.assertRaisesRegex(engine_runtime.EngineUnhealthy, "not ready"):
            runtime.submit(request(1))
        self.assertLess(time.monotonic() - started, 0.5)
        with self.assertRaises(TimeoutError):
            runtime.submit(request(1, deadline=-1.0))
        self.assertEqual(factory.processes, [])
        self.assertEqual(runtime._admission_slots._value, runtime.pending_limit)

    def test_late_process_factory_cannot_publish_ready_after_startup_expiry(self):
        release = threading.Event()
        created = threading.Event()
        factory = FakeFactory()

        def slow_factory():
            release.wait(1)
            process = factory()
            created.set()
            return process

        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=slow_factory, startup_timeout=0.02
        )
        self.addCleanup(runtime.close)
        try:
            with self.assertRaisesRegex(
                engine_runtime.EngineUnhealthy, "ReadyEvent timed out"
            ):
                runtime.wait_ready()
        finally:
            release.set()
        self.assertTrue(created.wait(0.5))
        self.assertIsNotNone(factory.processes[0].wait(0.5))
        self.assertFalse(runtime.ready)

    def test_write_lock_waits_consume_request_and_status_deadlines(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        with runtime._write_lock:
            for action in (
                lambda: runtime.status(timeout=0.01),
                lambda: runtime.submit(request(1, deadline=0.01)),
            ):
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    action()
                self.assertLess(time.monotonic() - started, 0.5)
        self.assertTrue(runtime.ready)
        self.assertEqual(runtime.pending_count, 0)
        self.assertEqual(runtime._status_waiters, {})
        self.assertEqual(factory.processes[0].stdin.records, [])
        call = runtime.submit(request(2))
        send_success(factory.processes[0], call)
        call.result(0.5)

    def test_cancel_write_timeout_fails_generation(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        runtime._thresholds = dataclasses.replace(
            runtime._thresholds, write_progress=0.02
        )
        call = runtime.submit(request(1))
        with runtime._write_lock:
            self.assertTrue(call.cancel())
        with self.assertRaisesRegex(
            engine_runtime.EngineUnhealthy, "end write timed out"
        ):
            call.result(0.5)
        self.assertEqual(runtime.pending_count, 0)
        self.assertFalse(runtime.ready)

    def test_nonblocking_retries_and_short_writes_preserve_exact_frame(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        stdin = factory.processes[0].stdin
        write = stdin.write
        attempts = 0

        def short_write(data):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return None
            if attempts == 2:
                raise BlockingIOError()
            return write(data[:7])

        with mock.patch.object(stdin, "write", side_effect=short_write):
            call = runtime.submit(request(1))
        self.assertGreater(attempts, 3)
        (frame,) = stdin.messages(wire.RequestFrame)
        self.assertEqual(frame.request_id, call.request_id)
        self.assertEqual(frame.prompt_tokens, array("I", (1, 2)))

    def test_partial_os_pipe_write_fails_generation_and_releases_all_calls(self):
        process = FakeProcess(1000)
        process.stdin.close()
        read_fd, write_fd = os.pipe()
        pipe = process.stdin = StallingPipe(write_fd)
        self.addCleanup(os.close, read_fd)
        replacement_factory = FakeFactory()
        processes = [process]

        def factory():
            return processes.pop() if processes else replacement_factory()

        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        runtime._thresholds = dataclasses.replace(
            runtime._thresholds, write_progress=0.15
        )
        failure_state = []

        def completed(_call):
            failure_state.append((runtime._write_lock.locked(), runtime.ready))
            # Re-entering submit from a terminal callback is refused at once.
            try:
                runtime.submit(request(2))
            except engine_runtime.EngineUnhealthy as error:
                failure_state.append(type(error))

        active = runtime.submit(request(1), on_complete=completed)
        os.read(read_fd, 65536)  # Drain just the first complete request.
        large = request(0, prompt_tokens=tuple(range(131072)), deadline=1.0)
        with ThreadPoolExecutor(max_workers=1) as executor:
            writer = executor.submit(runtime.submit, large)
            # The pipe now holds a real partial frame; no reader drains it,
            # and the writer, stalled within its write, holds the write lock.
            self.assertTrue(pipe.stalled.wait(5))
            self.assertTrue(runtime._write_lock.locked())
            with self.assertRaises(TimeoutError):
                runtime.status(timeout=0.01)
            pipe.release.set()
            with self.assertRaisesRegex(
                engine_runtime.EngineUnhealthy, "frame write timed out"
            ):
                writer.result(5)
        with self.assertRaises(engine_runtime.EngineUnhealthy):
            active.result(5)
        self.assertEqual(
            failure_state, [(False, False), engine_runtime.EngineUnhealthy]
        )
        self.assertIsNotNone(process.poll())
        self.assertTrue(runtime.wait_ready(5))
        recovered = runtime.submit(request(2))
        send_success(replacement_factory.processes[0], recovered)
        recovered.result(5)
        self.assertEqual(runtime.pending_count, 0)
        self.assertEqual(runtime.restart_count, 1)

    def test_a_broken_pipe_leaves_the_failure_to_the_reader(self):
        """A write that finds the engine dead before the reader has read the
        engine's last output leaves the failure to the reader, which reports
        every request that engine started (supervision.Quarantine)."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        heard = []
        runtime.on_engine_failure = lambda _error, _served, started, _exit: (
            heard.append(started)
        )
        call = runtime.submit(request(1))
        process = factory.processes[0]
        write_failed = threading.Event()

        def broken_pipe(_data):
            write_failed.set()
            raise BrokenPipeError(errno.EPIPE, "Broken pipe")

        # The reader takes the StartEvent only once the write has failed.
        with (
            starts_read_late(runtime, lambda _generation: write_failed),
            mock.patch.object(process.stdin, "write", side_effect=broken_pipe),
        ):
            process.send(wire.StartEvent(call.request_id, 0, 0))
            process.close_stdout()
            with self.assertRaises(engine_runtime.EngineUnhealthy) as writer:
                runtime.status(timeout=1.0)
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                call.result(1.0)
        self.assertEqual(heard, [frozenset({call.fingerprint})])
        # The writer raises the reader's failure.
        self.assertEqual(str(writer.exception), "native protocol reached EOF")

    def test_a_cancel_after_the_engine_exited_leaves_the_failure_to_the_reader(self):
        """A write that finds the engine exited, as a cancel or a token-mask
        response may, leaves the failure to the reader as a broken pipe does:
        the reader reports every request that engine started."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        heard = []
        runtime.on_engine_failure = lambda _error, _served, started, _exit: (
            heard.append(started)
        )
        call = runtime.submit(request(1))
        process = factory.processes[0]
        exit_seen = threading.Event()
        poll = process.poll

        def poll_seen():
            returncode = poll()
            if returncode is not None:
                exit_seen.set()
            return returncode

        # The reader takes the StartEvent only once a write has found the
        # engine exited.
        with (
            starts_read_late(runtime, lambda _generation: exit_seen),
            mock.patch.object(process, "poll", side_effect=poll_seen),
        ):
            process.send(wire.StartEvent(call.request_id, 0, 0))
            process.crash(signal.SIGSEGV)
            process.wait(1.0)
            self.assertTrue(call.cancel())
            with self.assertRaises(engine_runtime.EngineUnhealthy) as ended:
                call.result(1.0)
        self.assertEqual(heard, [frozenset({call.fingerprint})])
        # The call ends with the reader's failure.
        self.assertEqual(str(ended.exception), "the engine crashed with SIGSEGV")

    def test_a_write_waits_for_the_reader_no_longer_than_its_deadline(self):
        """A write that finds the engine gone waits for the reader at most
        until its caller's deadline, then raises what it met and still leaves
        the failure to the reader."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        heard = []
        runtime.on_engine_failure = lambda _error, _served, started, _exit: (
            heard.append(started)
        )
        call = runtime.submit(request(1))
        process = factory.processes[0]
        status_ended = threading.Event()
        broken_pipe = BrokenPipeError(errno.EPIPE, "Broken pipe")
        # The reader takes the StartEvent only once the status request has
        # ended.
        with (
            starts_read_late(runtime, lambda _generation: status_ended),
            mock.patch.object(process.stdin, "write", side_effect=broken_pipe),
        ):
            process.send(wire.StartEvent(call.request_id, 0, 0))
            process.close_stdout()
            with self.assertRaisesRegex(
                engine_runtime.EngineUnhealthy, "native protocol write failed"
            ):
                runtime.status(timeout=0.1)
            # The write failed nothing: the generation is the reader's to fail.
            self.assertEqual(heard, [])
            self.assertFalse(call.done)
            status_ended.set()
            with self.assertRaises(engine_runtime.EngineUnhealthy):
                call.result(1.0)
        self.assertEqual(heard, [frozenset({call.fingerprint})])

    def test_a_broken_pipe_met_on_the_reader_fails_the_engine_at_once(self):
        """A write from an event callback runs on the reader, which cannot
        wait for itself to fail the engine."""
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        self.addCleanup(runtime.close)
        # A reader that waited for itself would outlast the result's wait.
        runtime._thresholds = dataclasses.replace(runtime._thresholds, stop_grace=30.0)
        heard = []
        runtime.on_engine_failure = lambda _error, _served, started, _exit: (
            heard.append(started)
        )
        call = runtime.submit(request(1), on_event=lambda call, _event: call.stop())
        process = factory.processes[0]
        broken_pipe = BrokenPipeError(errno.EPIPE, "Broken pipe")
        with mock.patch.object(process.stdin, "write", side_effect=broken_pipe):
            process.send(wire.StartEvent(call.request_id, 0, 0))
            with self.assertRaisesRegex(
                engine_runtime.EngineUnhealthy, "native protocol write failed"
            ):
                call.result(1.0)
        self.assertEqual(heard, [frozenset({call.fingerprint})])

    def test_request_deadline_does_not_abandon_a_started_frame(self):
        process = FakeProcess(1000)
        process.stdin.close()
        read_fd, write_fd = os.pipe()
        process.stdin = os.fdopen(write_fd, "wb", buffering=0)
        self.addCleanup(os.close, read_fd)
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=lambda: process, eager_start=True
        )
        self.addCleanup(runtime.close)
        active = runtime.submit(request(1))
        os.read(read_fd, 65536)  # Drain just the first complete request.
        # A loaded CI runner once took over 0.1 s to start the frame.
        large = request(0, prompt_tokens=tuple(range(131072)), deadline=1.0)
        received = bytearray()
        with ThreadPoolExecutor(max_workers=1) as executor:
            writer = executor.submit(runtime.submit, large)
            self.assertTrue(select.select([read_fd], [], [], 1.0)[0])
            # The frame has started; let its request deadline pass mid-frame.
            time.sleep(max(0.0, large.deadline - time.monotonic()) + 0.2)
            self.assertFalse(writer.done())
            while not writer.done():
                if select.select([read_fd], [], [], 0.05)[0]:
                    received += os.read(read_fd, 1 << 20)
            call = writer.result(0)
        while select.select([read_fd], [], [], 0)[0]:
            received += os.read(read_fd, 1 << 20)
        frames = [
            message for message, _raw in native_peer.ClientFrameReader().feed(received)
        ]
        self.assertEqual([frame.request_id for frame in frames], [call.request_id])
        self.assertEqual(frames[0].prompt_tokens, large.frame.prompt_tokens)
        # The engine, not the transport, now fails the expired request alone.
        self.assertTrue(runtime.ready)
        self.assertFalse(active.done)
        self.assertEqual(runtime.pending_count, 2)


if __name__ == "__main__":
    unittest.main()
