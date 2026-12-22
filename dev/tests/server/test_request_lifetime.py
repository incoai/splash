import functools
import gc
import threading
import time
import unittest
import weakref
from array import array
from types import SimpleNamespace
from unittest import mock

from dev.tests.server_fixtures import FakeFactory, FakeTokenizer, request, send_success
from server import backend as backend_api
from server import protocol as wire
from server import runtime as engine_runtime
from server import server as api


class RequestLifetimeTests(unittest.TestCase):
    def setUp(self):
        enabled = gc.isenabled()
        gc.disable()
        if enabled:
            self.addCleanup(gc.enable)

    def backend(self):
        factory = FakeFactory()
        runtime = engine_runtime.MultiplexedRuntime(
            process_factory=factory, eager_start=True
        )
        backend = backend_api.NativeBackend(
            runtime, FakeTokenizer(), lambda _record: None
        )
        self.addCleanup(backend.close)
        return backend, factory.processes[0]

    def job(self):
        """A request of an image, what gives its pixels, as a weak reference,
        and the request, as one."""
        span = wire.ImageSpan(0, 1, 2, 2, 1, 2)
        job = backend_api.Job(
            request_id=1,
            prompt_tokens=array("I", [101, 102]),
            max_new_tokens=16,
            seed=0,
            sampling=wire.SamplingParameters(top_k=1),
            deadline=time.monotonic() + 30,
            image_spans=(span,),
            pixel_provider=functools.partial(
                lambda _index, size: bytes(size), size=span.pixel_bytes
            ),
        )
        return job, weakref.ref(job.pixel_provider), weakref.ref(job)

    def terminal(self, job):
        while True:
            event = job.events.get(timeout=2)
            if event[0] in ("done", "error"):
                return event

    def assert_released(self, sources, job):
        deadline = time.monotonic() + 1
        while job() is not None and time.monotonic() < deadline:
            threading.Event().wait(0.001)
        self.assertIsNone(job(), "request retained after all active holders left")
        self.assertIsNone(sources(), "the request's image sources outlived it")

    def test_native_terminals_release_the_request_without_cycle_collection(self):
        for outcome in (
            "complete",
            "cancel",
            "request_error",
            "callback_error",
            "runtime_callback_error",
            "shutdown",
        ):
            with self.subTest(outcome=outcome):
                backend, process = self.backend()
                job, sources, held = self.job()
                if outcome == "callback_error":

                    class Constraint:
                        def commit(self, _tokens):
                            raise api.APIError(400, "constraint callback failed")

                    job.constraint = Constraint()
                elif outcome == "runtime_callback_error":

                    def fail_event(*_args):
                        raise RuntimeError("event callback failed")

                    backend._on_event = fail_event
                backend.submit(job)
                call = backend.active[job.request_id].call
                if outcome in ("complete", "runtime_callback_error"):
                    send_success(process, call, tokens=(4,))
                elif outcome == "request_error":
                    process.send(
                        wire.ErrorEvent(
                            wire.FailureClass.REQUEST_ERROR,
                            call.request_id,
                            False,
                            b"capacity_exhausted",
                            b"could not allocate KV target: engine budget",
                            capacity_limit=wire.CapacityLimit.MEMORY,
                        )
                    )
                elif outcome == "shutdown":
                    backend.close()
                else:
                    count = 0
                    if outcome == "callback_error":
                        process.send(wire.StartEvent(call.request_id, 0, 0))
                        process.send(wire.TokensEvent(call.request_id, 0, (4,)))
                        process.stdin.wait_for(wire.CancelFrame)
                        count = 1
                    else:
                        backend.cancel(job)
                    process.send(
                        wire.DoneEvent(
                            call.request_id,
                            wire.FinishReason.CANCELLED,
                            2,
                            count,
                            100,
                            0,
                            100,
                            (),
                        )
                    )
                kind, result = self.terminal(job)
                self.assertEqual(
                    kind, "done" if outcome in ("complete", "cancel") else "error"
                )
                if outcome == "callback_error":
                    self.assertEqual(result.message, "constraint callback failed")
                    self.assertIsNone(result.__traceback__)
                elif outcome == "runtime_callback_error":
                    self.assertEqual(result.message, "event callback failed")
                    self.assertIsNone(call.callback_error.__traceback__)
                del call, job
                self.assert_released(sources, held)
                self.assertFalse(backend.active)

    def test_pre_admission_and_submit_failures_release_the_request(self):
        for outcome in ("expired", "closed", "full", "write_error"):
            with self.subTest(outcome=outcome):
                backend, _ = self.backend()
                job, sources, held = self.job()
                if outcome == "expired":
                    job.deadline = time.monotonic() - 1
                    backend.submit(job)
                elif outcome == "closed":
                    backend.close()
                    backend.submit(job)
                elif outcome == "full":
                    slots = backend.runtime._admission_slots
                    for _ in range(backend.runtime.pending_limit):
                        self.assertTrue(slots.acquire(blocking=False))
                    try:
                        backend.submit(job)
                    finally:
                        for _ in range(backend.runtime.pending_limit):
                            slots.release()
                else:

                    def fail_write(*_args, **_kwargs):
                        raise ValueError("write failed")

                    with mock.patch.object(
                        backend.runtime,
                        "_write_bytes",
                        new=fail_write,
                    ):
                        backend.submit(job)
                kind, error = self.terminal(job)
                self.assertEqual(kind, "error")
                self.assertIsNone(error.__traceback__)
                del job
                self.assert_released(sources, held)
                self.assertFalse(backend.active)

    def test_a_request_s_image_sources_go_once_it_ends(self):
        # What gives the pixels the engine asks for holds the image's
        # sources while the request runs, after its output began too, and
        # goes at its end, though its job may live on.
        backend, process = self.backend()
        job, sources, held = self.job()
        backend.submit(job)
        call = backend.active[job.request_id].call
        process.send(wire.PixelsRequestEvent(call.request_id, (0,)))
        (pixels,) = process.stdin.wait_for(wire.ImagePixelsFrame)
        self.assertEqual(len(pixels.pixels), job.image_spans[0].pixel_bytes)
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.TokensEvent(call.request_id, 0, (4,)))
        process.send(wire.PixelsRequestEvent(call.request_id, (0,)))
        process.stdin.wait_for(wire.ImagePixelsFrame, count=2)
        self.assertIsNotNone(sources())
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.STOP, 2, 1, 100, 0, 100, ()
            )
        )
        self.assertEqual(self.terminal(job)[0], "done")
        self.assertIsNone(sources())
        del call, job
        self.assert_released(sources, held)

    def test_mask_worker_releases_the_request_once_it_exits(self):
        backend, process = self.backend()
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        class Constraint:
            def masks(self, tokens, _parents):
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("test mask was not released")
                return b"\xff" * (8 * (len(tokens) + 1)), ()

        job, sources, held = self.job()
        job.constraint = Constraint()
        backend.submit(job)
        call = backend.active[job.request_id].call
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.MaskRequestEvent(call.request_id, 88, 2, (), ()))
        self.assertTrue(entered.wait(1))
        backend.cancel(job)
        process.send(
            wire.DoneEvent(
                call.request_id, wire.FinishReason.CANCELLED, 2, 0, 100, 0, 100, ()
            )
        )
        self.assertEqual(self.terminal(job)[0], "done")
        del call, job
        self.assertIsNotNone(held())
        release.set()
        self.assert_released(sources, held)

    def test_a_terminal_call_drops_its_callback_once_it_returns(self):
        job, sources, held = self.job()
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        # The callback holds the request, as a backend's holds its state.
        def callback(_call, _event, _request=job):
            entered.set()
            if not release.wait(2):
                raise TimeoutError("test callback was not released")

        call = engine_runtime.RuntimeCall(None, 1, 1, request(100), callback, None)
        del job, callback
        thread = threading.Thread(target=call._emit, args=(None,))
        thread.start()
        self.assertTrue(entered.wait(1))
        call._set_terminal(error=engine_runtime.RuntimeClosed("finished"))
        release.set()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(call.callback_error)
        self.assert_released(sources, held)

    def test_callback_failure_after_native_failure_does_not_retain_retired_state(self):
        backend, process = self.backend()
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        class Constraint:
            def commit(self, _tokens):
                entered.set()
                if not release.wait(2):
                    raise TimeoutError("test callback was not released")
                raise api.APIError(400, "late callback failure")

        job, sources, held = self.job()
        job.constraint = Constraint()
        backend.submit(job)
        call = backend.active[job.request_id].call
        process.send(wire.StartEvent(call.request_id, 0, 0))
        process.send(wire.TokensEvent(call.request_id, 0, (4,)))
        self.assertTrue(entered.wait(1))
        # The failure starts a replacement engine with a reader of its own.
        reader = backend.runtime._reader_thread
        backend.runtime._fail_generation(
            call.generation, engine_runtime.EngineUnhealthy("native failed")
        )
        self.assertEqual(self.terminal(job)[0], "error")
        self.assertIsNotNone(held())
        release.set()
        reader.join(1)
        self.assertFalse(reader.is_alive())
        del call, job
        self.assert_released(sources, held)

    def test_callback_diagnostics_do_not_retain_request_frames(self):
        for completion in (False, True):
            with self.subTest(completion=completion):
                job, sources, held = self.job()

                def callback(*_args, request_job=job):
                    try:
                        raise ValueError("inner failure")
                    except ValueError as cause:
                        raise RuntimeError("callback failed") from cause

                # A failed event callback cancels its call.
                client = SimpleNamespace(_end_call=lambda _call, _frame: None)
                call = engine_runtime.RuntimeCall(
                    client,
                    1,
                    1,
                    request(100),
                    None if completion else callback,
                    callback if completion else None,
                )
                if not completion:
                    call._emit(None)
                    self.assertTrue(call.end_requested)
                call._set_terminal(error=engine_runtime.RuntimeClosed("finished"))
                failure = call.callback_error
                self.assertIsInstance(failure, RuntimeError)
                self.assertEqual(str(failure), "callback failed")
                self.assertIsNone(failure.__traceback__)
                self.assertIsNone(failure.__context__)
                self.assertIsNone(failure.__cause__)
                del call, job, callback
                self.assert_released(sources, held)


if __name__ == "__main__":
    unittest.main()
