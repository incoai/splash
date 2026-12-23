import contextlib
import dataclasses
import io
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import transformers

from dev.tests import native_peer
from dev.tests.installer_fixtures import DENSE, MODEL, family_config
from dev.tests.server_fixtures import (
    NO_THINKING_END,
    FakeFactory,
    FakeRuntime,
    console_written,
    engine_ready,
    keep_stop_signals,
    main_args,
    unprepared_hold,
    wait_until,
)
from install import families
from server import backend as backend_api
from server import diagnostics
from server import protocol as native_wire
from server import server as api
from server.origins import ANY_ORIGIN

# The goldens the app reads the server's records by.
GOLDEN = Path(__file__).parent


class ServerMainTests(unittest.TestCase):
    def test_sigterm_uses_the_normal_main_cleanup_path(self):
        # Without a drain (--shutdown-timeout 0), as before drains existed.
        args = main_args(shutdown_timeout=0)
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(262144)
        runtime.gpu_share = None
        backend = mock.Mock()
        server = mock.Mock(server_port=8000)
        tokenizer = object()
        handlers = {}
        order = []
        closing_handlers = []

        def install(signum, handler):
            if handler is api._interrupt:
                handlers[signum] = handler
                return signal.SIG_DFL
            handlers[signum] = handler
            self.assertIn(signum, (signal.SIGTERM, signal.SIGINT))
            if handler is not signal.SIG_IGN:
                self.assertEqual(signum, signal.SIGINT)

        def close_backend():
            closing_handlers.append(dict(handlers))
            # The server stops accepting before the engine's stop, which can
            # take seconds.
            self.assertTrue(server.socket.close.called)

        backend.close.side_effect = close_backend

        def serve():
            self.assertEqual(set(handlers), {signal.SIGTERM, signal.SIGINT})
            handlers[signal.SIGTERM](signal.SIGTERM, None)

        def bind(*_, **__):
            return server

        server.server_bind.side_effect = lambda: order.append("bind")

        runtime.wait_ready.side_effect = lambda: order.append("runtime") or True
        server.serve_forever.side_effect = serve
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained", return_value=tokenizer
            ),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ) as runtime_type,
            mock.patch.object(
                api, "NativeBackend", return_value=backend
            ) as backend_type,
            mock.patch.object(api, "ConstraintFactory", return_value=object()),
            mock.patch.object(api, "Frontend", return_value=mock.Mock()) as app_type,
            mock.patch.object(api, "FrontendServer", side_effect=bind),
            mock.patch.object(api.signal, "signal", side_effect=install),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            api.main()
        self.assertEqual(
            handlers, {signal.SIGTERM: signal.SIG_IGN, signal.SIGINT: signal.SIG_IGN}
        )
        # While the engine exits gracefully, a second Ctrl+C stops it now.
        (closing,) = closing_handlers
        self.assertIs(closing[signal.SIGTERM], signal.SIG_IGN)
        runtime.kill.assert_not_called()
        closing[signal.SIGINT](signal.SIGINT, None)
        runtime.kill.assert_called_once_with()
        command = ["splash", "serve-native", "model", "auto", "auto"]
        runtime_type.assert_called_once_with(
            command, relaunch_command=mock.ANY, pending_limit=args.queue_size
        )
        # Every relaunch asks for the context the first engine served.
        relaunch_command = runtime_type.call_args.kwargs["relaunch_command"]
        self.assertEqual(
            relaunch_command(engine_ready(61433)),
            [*command, "--relaunch-context", "61433"],
        )
        # And the GPU share POST /v1/gpu-share set last.
        runtime.gpu_share = 75
        self.assertEqual(
            relaunch_command(engine_ready(61433)),
            [*command, "--gpu-share", "75", "--relaunch-context", "61433"],
        )
        backend_type.assert_called_once_with(
            runtime,
            tokenizer,
            request_logger=diagnostics.print_request,
            thinking_end=None,
        )
        # No --request-timeout, no deadline.
        self.assertEqual(app_type.call_args.args[3], math.inf)
        runtime.wait_ready.assert_called_once_with()
        server.serve_forever.assert_called_once()
        server.server_close.assert_called_once()
        backend.close.assert_called_once()
        server.server_bind.assert_called_once_with()
        server.server_activate.assert_called_once_with()
        self.assertEqual(order, ["bind", "runtime"])

    def test_a_first_stop_signal_drains_and_a_second_stops_at_once(self):
        # The first SIGTERM drains: serving goes on, so that new requests get
        # 503 server_shutdown, while the backend lets running requests finish
        # for --shutdown-timeout; then the server stops as before, its
        # engine's flush included. A second signal during the drain stops at
        # once.
        for second in (False, True):
            with self.subTest(second_signal=second):
                args = main_args(shutdown_timeout=4.5)
                runtime = mock.Mock()
                runtime.capabilities = engine_ready(262144)
                backend = mock.Mock()
                server = mock.Mock(server_port=8000)
                handlers = {}
                serving = []
                drained = threading.Event()

                def install(signum, handler):
                    handlers[signum] = handler

                def drain(seconds):
                    drained.set()
                    return 1

                backend.drain.side_effect = drain
                shut = threading.Event()
                server.shutdown.side_effect = shut.set

                def serve():
                    serving.append(len(serving))
                    if len(serving) == 1:
                        handlers[signal.SIGTERM](signal.SIGTERM, None)
                    elif second:
                        handlers[signal.SIGINT](signal.SIGINT, None)
                    else:
                        # Serving goes on until the drain ends it.
                        self.assertTrue(shut.wait(2))

                server.serve_forever.side_effect = serve
                with (
                    mock.patch.object(api, "parse_args", return_value=args),
                    unprepared_hold(),
                    mock.patch.object(api, "load_thinking_key", return_value=None),
                    mock.patch.object(
                        transformers.AutoTokenizer,
                        "from_pretrained",
                        return_value=object(),
                    ),
                    mock.patch.object(api, "validate_tokenizer"),
                    mock.patch.object(api, "check_capabilities"),
                    mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
                    mock.patch.object(
                        api.engine_runtime, "MultiplexedRuntime", return_value=runtime
                    ),
                    mock.patch.object(api, "NativeBackend", return_value=backend),
                    mock.patch.object(api, "ConstraintFactory", return_value=object()),
                    mock.patch.object(api, "Frontend", return_value=mock.Mock()),
                    mock.patch.object(api, "FrontendServer", return_value=server),
                    mock.patch.object(api.signal, "signal", side_effect=install),
                    mock.patch("sys.stdout", new_callable=io.StringIO) as output,
                ):
                    api.main()
                    # The drain's last line is printed before it ends serving
                    # (server.shutdown, which the second serve waits on), and
                    # the console thread writes it after: wait for that write.
                    console_written()
                self.assertEqual(serving, [0, 1])
                if not second:
                    backend.drain.assert_called_once_with(4.5)
                    self.assertIn(
                        "Stopping · running requests get up to 4.5 s to finish",
                        output.getvalue(),
                    )
                    self.assertIn(
                        "Stopping · 1 request still running after 4.5 s end now",
                        output.getvalue(),
                    )
                backend.close.assert_called_once()
                server.server_close.assert_called_once()
                runtime.kill.assert_not_called()

    def test_main_takes_vision_from_the_ready_event(self):
        args = main_args()
        for vision in (True, False):
            with self.subTest(vision=vision):
                runtime = mock.Mock()
                runtime.capabilities = engine_ready(131072, vision=vision)
                with (
                    mock.patch.object(api, "parse_args", return_value=args),
                    unprepared_hold(),
                    mock.patch.object(api, "load_thinking_key", return_value=None),
                    mock.patch.object(
                        transformers.AutoTokenizer,
                        "from_pretrained",
                        return_value=object(),
                    ),
                    mock.patch.object(api, "validate_tokenizer"),
                    mock.patch.object(api, "check_capabilities"),
                    mock.patch.object(
                        api, "ChatTemplates", **NO_THINKING_END
                    ) as templates_type,
                    mock.patch.object(
                        api.engine_runtime,
                        "MultiplexedRuntime",
                        return_value=runtime,
                    ),
                    mock.patch.object(api, "NativeBackend"),
                    mock.patch.object(api, "ConstraintFactory"),
                    mock.patch.object(api, "Frontend") as app_type,
                    mock.patch.object(
                        api,
                        "FrontendServer",
                        return_value=mock.Mock(server_port=8000),
                    ),
                    mock.patch.object(api.signal, "signal"),
                    mock.patch.object(api, "print_status") as status,
                ):
                    api.main()
                self.assertIs(
                    app_type.call_args.kwargs["chat_templates"],
                    templates_type.return_value,
                )
                describe = templates_type.return_value.describe
                describe.assert_called_once_with()
                self.assertIn(
                    mock.call(f"Chat template · {describe.return_value}"),
                    status.call_args_list,
                )
                self.assertIn(
                    mock.call(
                        "Ready · test-model · context 128K"
                        + ("" if vision else " · text only")
                        + " · http://127.0.0.1:8000"
                    ),
                    status.call_args_list,
                )

    def main_starting(
        self, args, runtime, tokenizer=None, family="Qwen3.8-27B", server=None
    ):
        """main() over a runtime stand-in, serving a model of `family` through
        `server`, a FrontendServer stand-in, its prints captured: its
        patches."""
        return (
            mock.patch.object(api, "parse_args", return_value=args),
            unprepared_hold(family),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer,
                "from_pretrained",
                return_value=tokenizer or object(),
            ),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ),
            mock.patch.object(api, "NativeBackend"),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "Frontend"),
            mock.patch.object(
                api,
                "FrontendServer",
                return_value=server or mock.Mock(server_port=8000),
            ),
            mock.patch.object(api.signal, "signal"),
            mock.patch.object(api.os, "getpid", return_value=4242),
        )

    def main_started(self, args, server=None):
        """main() on args up to serving, through `server` where given: its
        status lines, and the calls that made its FrontendServer and its
        runtime."""
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(args, runtime, server=server):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(api, "check_capabilities"))
            status = stack.enter_context(mock.patch.object(api, "print_status"))
            api.main()
            return (
                status.call_args_list,
                api.FrontendServer.call_args,
                api.engine_runtime.MultiplexedRuntime.call_args,
            )

    def test_main_serves_the_context_the_engine_announces(self):
        """The engine is authoritative for its context: it refuses a
        --max-context it cannot serve, and the server serves what it
        announces, past the native window too."""
        for max_context, window in ((1010000, 1010000), (None, 262144)):
            with self.subTest(max_context=max_context):
                runtime = mock.Mock()
                runtime.capabilities = engine_ready(window)
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(
                        main_args(max_context=max_context), runtime
                    ):
                        stack.enter_context(patch)
                    stack.enter_context(mock.patch.object(api, "check_capabilities"))
                    status = stack.enter_context(mock.patch.object(api, "print_status"))
                    api.main()
                context = "1,010,000" if window == 1010000 else "256K"
                status.assert_any_call(
                    f"Ready · test-model · context {context} · text only"
                    " · http://127.0.0.1:8000"
                )

    def test_main_makes_pictures_and_videos_only_if_asked(self):
        for asked in (False, True):
            args = main_args(generation=asked, generation_adapters=Path("loras"))
            server = mock.Mock(server_port=8000, generation_jobs=None)
            with (
                self.subTest(asked=asked),
                mock.patch.object(api.generation_jobs, "GenerationJobs") as made,
                mock.patch.object(api.dialects.generation, "models", return_value=[]),
            ):
                printed, _, _ = self.main_started(args, server=server)
                line = "Generation · no model: splash generate installs one"
                self.assertEqual(mock.call(line) in printed, asked)
                self.assertEqual(made.call_count, int(asked))
                if asked:
                    self.assertEqual(made.call_args.args[1], Path("loras"))
                    self.assertIs(server.generation_jobs, made.return_value)
                    # What it makes ends before the engine does, and its files
                    # go once nobody reads them.
                    self.assertEqual(
                        made.return_value.mock_calls,
                        [mock.call.stop(), mock.call.close()],
                    )

    def test_main_checks_the_tokenizer_against_the_engines_ready(self):
        """Once the engine is Ready, a tokenizer whose stop texts are not its
        stop tokens fails the start as the model's, naming both."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        tokenizer = mock.Mock(eos_token_id=248046)
        tokenizer.get_vocab.return_value = {"<|im_end|>": 248046, "x": 1}
        tokenizer.encode.side_effect = lambda text, **_: {
            "<|endoftext|>": [248045],
            "<|im_end|>": [248046],
        }[text]
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(
                main_args(serve_record=record), runtime, tokenizer
            ):
                stack.enter_context(patch)
            status = stack.enter_context(mock.patch.object(api, "print_status"))
            with self.assertRaises(SystemExit):
                api.main()
        message = (
            "the tokenizer encodes the stop texts ('<|endoftext|>', "
            "'<|im_end|>') as tokens (248045, 248046), but the native model "
            "stops at (248044, 248046)"
        )
        status.assert_any_call(f"Error · {message}", error=True)
        self.assertEqual(
            json.loads(record.read_text())["failure"],
            {"kind": "model", "message": message},
        )

    def test_every_failed_start_records_its_kind(self):
        """A tokenizer the loader cannot read fails the start as the model's;
        an error the server does not expect, as internal, its traceback kept.
        Either way the record names the failure, so the app reports it
        instead of a crash."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        for fault, ends, written in (
            (
                mock.patch.object(
                    transformers.AutoTokenizer,
                    "from_pretrained",
                    side_effect=KeyError("added_tokens"),
                ),
                SystemExit,
                {
                    "kind": "model",
                    "message": "cannot load the tokenizer of test-model: "
                    "KeyError: 'added_tokens'",
                },
            ),
            (
                mock.patch.object(
                    api, "check_capabilities", side_effect=AttributeError("vision")
                ),
                AttributeError,
                {"kind": "internal", "message": "AttributeError: vision"},
            ),
        ):
            with self.subTest(kind=written["kind"]):
                runtime = mock.Mock()
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(
                        main_args(serve_record=record), runtime
                    ):
                        stack.enter_context(patch)
                    stack.enter_context(fault)
                    stack.enter_context(mock.patch.object(api, "print_status"))
                    with self.assertRaises(ends):
                        api.main()
                self.assertEqual(
                    json.loads(record.read_text()),
                    {"pid": 4242, "phase": "failed", "failure": written},
                )

    def test_a_start_writes_its_serve_record(self):
        """The record says the server is loading while the engine starts,
        warming once the engine says it warms up, with the steps of its
        warm-up done of all (serve_record_warming_golden.json), then, for a
        start the engine refuses, the engine's class and numbers, as the app
        reads them (serve_record_golden.json); for one the server refuses, its
        own class."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        warming = json.loads((GOLDEN / "serve_record_warming_golden.json").read_text())
        golden = json.loads((GOLDEN / "serve_record_golden.json").read_text())
        failure = golden["failure"]
        event = native_wire.StartFailedEvent(
            native_wire.StartFailureKind.MEMORY_BUDGET,
            native_wire.ShortfallBound.MAX_MEMORY,
            failure["required_bytes"],
            failure["budget_bytes"],
            failure["plan_context_tokens"],
            failure["message"].encode(),
        )
        for error, written in (
            (api.engine_runtime.EngineStartFailed(event), golden),
            (
                api.engine_runtime.EngineUnhealthy("native protocol reached EOF"),
                {
                    "pid": 4242,
                    "phase": "failed",
                    "failure": {
                        "kind": "internal",
                        "message": "native protocol reached EOF",
                    },
                },
            ),
            (
                api.ModelError("the model has no chat template"),
                {
                    "pid": 4242,
                    "phase": "failed",
                    "failure": {
                        "kind": "model",
                        "message": "the model has no chat template",
                    },
                },
            ),
        ):
            with self.subTest(error=type(error).__name__):
                runtime = mock.Mock()
                phases = []

                def refuse(runtime=runtime, phases=phases, error=error):
                    phases.append(json.loads(record.read_text()))
                    runtime.on_warming(native_wire.WarmingEvent(**warming["warmup"]))
                    phases.append(json.loads(record.read_text()))
                    raise error

                runtime.wait_ready.side_effect = refuse
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(
                        main_args(serve_record=record), runtime
                    ):
                        stack.enter_context(patch)
                    status = stack.enter_context(mock.patch.object(api, "print_status"))
                    with self.assertRaises(SystemExit):
                        api.main()
                self.assertEqual(phases, [{"pid": 4242, "phase": "loading"}, warming])
                # The console says it too, for a start the app does not follow.
                status.assert_any_call("Warming up · 3 of 9 steps")
                self.assertEqual(json.loads(record.read_text()), written)
                self.assertEqual(list(record.parent.iterdir()), [record])

    def test_the_engines_refusals_before_it_plans_reach_the_serve_record(self):
        """The engine (build/splash, which make test-python builds) refuses a
        MAX_CONTEXT past the model's, a root without the model's directories,
        a model it cannot serve and a loop adapter over a target other than
        Qwen4's before it plans a start: the serve record keeps each refusal's
        class and the words the engine reported."""
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        record = directory / "s.json"

        def model_root(name, **text_config):
            root = directory / name
            (root / "target").mkdir(parents=True)
            (root / "draft").mkdir()
            (root / "model.json").write_text(
                json.dumps(
                    {
                        "version": 1,
                        "model": MODEL,
                        "target_format": "mlx-affine",
                        "vision_format": "none",
                    }
                )
            )
            config = family_config(DENSE)
            config["text_config"] |= text_config
            (root / "config.json").write_text(json.dumps(config))
            (root / "draft/config.json").write_text(
                json.dumps(family_config(DENSE, "draft/config.json"))
            )
            return root

        bare = directory / "bare"
        bare.mkdir()
        adapter = api.ROOT / "dev/tests/fixtures/loop-adapter"
        for root, max_context, loop_adapter, kind, names in (
            (model_root("served"), 1_010_001, None, "configuration", "1010000"),
            (bare, None, None, "model", "target/"),
            (model_root("unserved", model_type="llama"), None, None, "model", "llama"),
            (model_root("looped"), None, adapter, "model", "a Qwen4 target alone"),
        ):
            with self.subTest(root=root.name):
                args = main_args(
                    model_root=str(root),
                    max_context=max_context,
                    loop_adapter=loop_adapter,
                    binary=str(api.ROOT / "build/splash"),
                    serve_record=record,
                )
                stderr = directory / f"{root.name}.stderr"

                # The engine under a HOME of its own, its report kept apart.
                def spawn(command=api._native_command(args, root), stderr=stderr):
                    with stderr.open("wb") as report:
                        return subprocess.Popen(
                            command,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=report,
                            bufsize=0,
                            env=os.environ | {"HOME": str(directory)},
                        )

                runtime = api.engine_runtime.MultiplexedRuntime(process_factory=spawn)
                self.addCleanup(runtime.close)
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(args, runtime):
                        stack.enter_context(patch)
                    stack.enter_context(mock.patch.object(api, "print_status"))
                    with self.assertRaises(SystemExit):
                        api.main()
                failure = json.loads(record.read_text())["failure"]
                self.assertEqual(failure["kind"], kind)
                self.assertIn(names, failure["message"])
                self.assertIn(
                    f"error: {failure['message']}", stderr.read_text().splitlines()
                )

    def test_a_start_names_the_loop_adapter_it_serves_and_its_passes(self):
        """The console and the log say a loop runs: the adapter, by the name
        it was given, and the passes its manifest names. A Hub one serves from
        the folder the Hub cache holds it in (hub.loop_adapter_folder)."""
        adapter = api.ROOT / "dev/tests/fixtures/loop-adapter"
        named = api.serve_options.HubLoopAdapter("owner/looped", "mlx/default_t3")
        for loop_adapter in (adapter, named):
            with self.subTest(loop_adapter=str(loop_adapter)):
                args = main_args(loop_adapter=loop_adapter)
                runtime = mock.Mock()
                runtime.capabilities = engine_ready(131072)
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(args, runtime):
                        stack.enter_context(patch)
                    stack.enter_context(mock.patch.object(api, "check_capabilities"))
                    status = stack.enter_context(mock.patch.object(api, "print_status"))
                    folder = stack.enter_context(
                        mock.patch.object(
                            api.hub, "loop_adapter_folder", return_value=adapter
                        )
                    )
                    api.main()
                folder.assert_called_once_with(loop_adapter)
                self.assertEqual(args.loop_adapter, adapter)
                status.assert_any_call(f"Loop adapter · {loop_adapter}, 3 passes")

    def test_a_loop_manifest_names_its_passes_as_a_whole_number(self):
        """The passes a start reports are the manifest's whole number; a
        boolean, which JSON tells apart from one, names no count."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = folder / api.serve_options.LOOP_ADAPTER_FILES[0]
        for passes, named in ((3, 3), (True, None), (3.0, None), ("3", None)):
            with self.subTest(passes=passes):
                manifest.write_text(json.dumps({"num_passes": passes}))
                self.assertEqual(api._loop_passes(folder), named)

    def test_an_effort_for_every_request_needs_a_model_that_takes_one(self):
        """--reasoning-effort stops the start of a model that decides itself
        whether to reason, before its tokenizer loads, as a refusal of the
        command line; the frontend of a model that takes an effort gets it."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        args = main_args(serve_record=record, reasoning_effort="none")
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(args, mock.Mock(), family="Flint"):
                stack.enter_context(patch)
            status = stack.enter_context(mock.patch.object(api, "print_status"))
            with self.assertRaises(SystemExit):
                api.main()
            transformers.AutoTokenizer.from_pretrained.assert_not_called()
        message = (
            "--reasoning-effort cannot set how test-model reasons: a Flint model "
            "decides each turn whether to reason, whatever effort its prompt names"
        )
        status.assert_any_call(f"Error · {message}", error=True)
        self.assertEqual(
            json.loads(record.read_text())["failure"],
            {"kind": "configuration", "message": message},
        )
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(args, runtime):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(api, "check_capabilities"))
            stack.enter_context(mock.patch.object(api, "print_status"))
            api.main()
            self.assertEqual(api.Frontend.call_args.kwargs["reasoning_effort"], "none")

    def test_a_video_s_frames_are_served_within_the_pixel_cap(self):
        """The engine holds a video's groups to the patches --max-image-pixels
        allows, as it holds an image: under a lower cap the frontend resizes
        a frame into fewer tokens, and the engine stages a video of them."""
        for args, tokens, staged in (
            (main_args(), 256, "1445068800"),
            (main_args(max_image_pixels=65536), 16, "90316800"),
        ):
            with self.subTest(max_image_pixels=args.max_image_pixels):
                runtime = mock.Mock()
                runtime.capabilities = engine_ready(131072)
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(
                        args, runtime, family="Muse-Glimmer-1.5-30B"
                    ):
                        stack.enter_context(patch)
                    stack.enter_context(mock.patch.object(api, "check_capabilities"))
                    stack.enter_context(mock.patch.object(api, "print_status"))
                    api.main()
                    served = api.Frontend.call_args.kwargs["video_format"]
                    command = api.engine_runtime.MultiplexedRuntime.call_args.args[0]
                self.assertEqual(served.frame_tokens, tokens)
                self.assertEqual(
                    command[command.index("--max-video-bytes") + 1], staged
                )

    def test_a_port_the_server_cannot_bind_is_recorded_as_the_port(self):
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(
                main_args(serve_record=record), mock.Mock()
            ):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(api, "print_status"))
            api.FrontendServer.return_value.server_bind.side_effect = OSError(
                48, "Address already in use"
            )
            with self.assertRaises(SystemExit):
                api.main()
        self.assertEqual(
            json.loads(record.read_text())["failure"],
            {
                "kind": "port",
                "message": "unable to start HTTP server: [Errno 48] Address already in use",
            },
        )

    def test_a_server_says_ready_in_its_record_once_it_answers(self):
        """The record says ready once the server listens, before it serves."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        phases = []
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(main_args(serve_record=record), runtime):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(api, "check_capabilities"))
            stack.enter_context(mock.patch.object(api, "print_status"))
            server = api.FrontendServer.return_value
            server.serve_forever.side_effect = lambda: phases.append(
                (server.server_activate.called, json.loads(record.read_text()))
            )
            api.main()
        self.assertEqual(phases, [(True, {"pid": 4242, "phase": "ready"})])

    def test_a_server_that_stops_restarting_its_engine_exits_saying_why(self):
        """A server whose engine fails past restarting stops as SIGTERM stops
        it, its engine closed, and exits with status 69 (EX_UNAVAILABLE), its
        record naming why as the app reads it (serve_record_stopped_golden.json),
        so that what supervises it, launchd's KeepAlive or the app, sees it end
        (it went on answering /health, every request refused, until someone
        restarted it)."""
        keep_stop_signals(self)
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        runtime = FakeRuntime()
        refused = native_wire.StartFailedEvent(
            native_wire.StartFailureKind.CONFIGURATION,
            native_wire.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            0,
            b"--kv-format bf16 is refused",
        )
        # The first engine is ready; its relaunch is refused, which every
        # relaunch would be.
        runtime.wait_ready = mock.Mock(
            side_effect=[True, api.engine_runtime.EngineStartFailed(refused)]
        )
        server = mock.Mock(server_port=8000)

        def serve():
            runtime.ready = False
            runtime.on_engine_failure(
                api.engine_runtime.EngineUnhealthy("native protocol reached EOF"),
                1.0,
                frozenset(),
                lambda: None,
            )
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                time.sleep(0.01)
            self.fail("still serving after its engine stopped")

        server.serve_forever.side_effect = serve
        with (
            mock.patch.object(
                api, "parse_args", return_value=main_args(serve_record=record)
            ),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(transformers.AutoTokenizer, "from_pretrained"),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "Frontend"),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api, "print_status"),
            mock.patch.object(backend_api, "print_status") as console,
            self.assertRaises(SystemExit) as ended,
        ):
            api.main()
        self.assertEqual(ended.exception.code, os.EX_UNAVAILABLE)
        golden = json.loads((GOLDEN / "serve_record_stopped_golden.json").read_text())
        self.assertEqual(
            console.call_args_list[-1].args[0],
            f"Engine stopped · {golden['failure']['message']}",
        )
        self.assertTrue(runtime.closed)
        server.socket.close.assert_called_once_with()
        server.server_close.assert_called_once_with()
        self.assertEqual(json.loads(record.read_text()), golden | {"pid": os.getpid()})

    def main_relaunching(self, record, serve, relaunch=lambda: None):
        """main() over a real backend and a runtime stand-in whose engine is
        relaunched: its patches. `serve(fail)` runs once the server is ready,
        where fail() fails the engine that serves; `relaunch()` runs as the
        engine started in its place loads."""
        runtime = FakeRuntime()
        starts = []

        def wait_ready():
            starts.append(None)
            if len(starts) > 1:
                relaunch()
            runtime.ready = True
            return True

        def fail():
            runtime.ready = False
            runtime.on_engine_failure(
                api.engine_runtime.EngineUnhealthy("native protocol reached EOF"),
                1.0,
                frozenset(),
                lambda: None,
            )

        runtime.wait_ready = wait_ready
        server = mock.Mock(server_port=8000)
        server.serve_forever.side_effect = lambda: serve(fail)
        return (
            mock.patch.object(
                api, "parse_args", return_value=main_args(serve_record=record)
            ),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(transformers.AutoTokenizer, "from_pretrained"),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "Frontend"),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api, "print_status"),
            mock.patch.object(backend_api, "print_status"),
        )

    def test_the_record_follows_a_relaunch(self):
        """The record follows the engine's life, not its first start alone:
        once the engine of a ready server fails it says recovering, as the
        app reads it (serve_record_recovering_golden.json), while the engine
        started in its place loads, and ready again once that one serves,
        under the same pid (it said ready throughout, so that what supervised
        the server by the file took the relaunch's load for a runaway)."""
        keep_stop_signals(self)
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"
        golden = json.loads(
            (GOLDEN / "serve_record_recovering_golden.json").read_text()
        )
        phases = []

        def read():
            return json.loads(record.read_text())

        def serve(fail):
            phases.append(read())
            fail()
            wait_until(
                lambda: read()["phase"] == "ready", "the record did not say ready"
            )
            phases.append(read())

        with contextlib.ExitStack() as stack:
            for patch in self.main_relaunching(
                record, serve, relaunch=lambda: phases.append(read())
            ):
                stack.enter_context(patch)
            api.main()
        ready = {"pid": os.getpid(), "phase": "ready"}
        self.assertEqual(phases, [ready, golden | {"pid": os.getpid()}, ready])
        self.assertEqual(list(record.parent.iterdir()), [record])

    def test_a_ready_server_serves_on_when_its_record_cannot_be_written(self):
        """A record a ready server cannot write, its directory gone, is a
        warning line and nothing more: through its engine's failure and the
        relaunch the server serves on and stops as any other does, where the
        start's ready record that cannot be written ends the start."""
        keep_stop_signals(self)
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "run").mkdir()
        record = directory / "run/s.json"
        relaunched = threading.Event()
        log = self.enterContext(mock.patch("sys.stderr", io.StringIO()))
        warning = (
            f" Warning · cannot write the serve record {record}: "
            "No such file or directory"
        )

        def warnings():
            console_written()
            return log.getvalue().count(warning)

        def serve(fail):
            (directory / "run").rename(directory / "moved")
            fail()
            self.assertTrue(relaunched.wait(5))
            # One for the failure and one for the relaunch that serves.
            wait_until(lambda: warnings() == 2, "two warnings were not written")

        with contextlib.ExitStack() as stack:
            for patch in self.main_relaunching(record, serve, relaunch=relaunched.set):
                stack.enter_context(patch)
            api.main()
        self.assertEqual(
            [line.partition(" ")[2] for line in log.getvalue().splitlines()],
            [warning.strip()] * 2,
        )
        self.assertEqual(
            json.loads((directory / "moved/s.json").read_text()),
            {"pid": os.getpid(), "phase": "ready"},
        )

    def test_a_failed_start_whose_record_cannot_be_written_ends_as_it_would(self):
        """With the record's directory gone, a start the server refuses still
        exits with status 1 and an error it does not expect still raises
        itself: the record cannot replace the failure."""
        record = Path(self.enterContext(tempfile.TemporaryDirectory())) / "gone/s.json"
        for fault, ends in (
            (
                mock.patch.object(
                    transformers.AutoTokenizer,
                    "from_pretrained",
                    side_effect=KeyError("added_tokens"),
                ),
                SystemExit,
            ),
            (
                mock.patch.object(
                    api, "check_capabilities", side_effect=AttributeError("vision")
                ),
                AttributeError,
            ),
        ):
            with self.subTest(ends=ends.__name__):
                with contextlib.ExitStack() as stack:
                    for patch in self.main_starting(
                        main_args(serve_record=record), mock.Mock()
                    ):
                        stack.enter_context(patch)
                    stack.enter_context(fault)
                    stack.enter_context(mock.patch.object(api, "print_status"))
                    log = stack.enter_context(mock.patch("sys.stderr", io.StringIO()))
                    with self.assertRaises(ends) as ended:
                        api.main()
                if ends is SystemExit:
                    self.assertEqual(ended.exception.code, 1)
                console_written()
                self.assertIn(
                    f"Warning · cannot write the serve record {record}: "
                    "No such file or directory",
                    log.getvalue(),
                )

    def test_a_server_whose_ready_record_cannot_be_written_ends_before_serving(self):
        """The app takes a server for ready from its record alone: one that
        cannot say ready in it, its directory gone once it listens, has not
        started and exits with status 1 before it serves, its one error
        naming the record and the system's error, so that the app sees it
        stop instead of waiting on it."""
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "run").mkdir()
        record = directory / "run/s.json"
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        with contextlib.ExitStack() as stack:
            for patch in self.main_starting(main_args(serve_record=record), runtime):
                stack.enter_context(patch)
            stack.enter_context(mock.patch.object(api, "check_capabilities"))
            output = stack.enter_context(mock.patch("sys.stdout", io.StringIO()))
            log = stack.enter_context(mock.patch("sys.stderr", io.StringIO()))
            server = api.FrontendServer.return_value
            server.server_activate.side_effect = lambda: (directory / "run").rename(
                directory / "moved"
            )
            with self.assertRaises(SystemExit) as ended:
                api.main()
        self.assertEqual(ended.exception.code, 1)
        server.serve_forever.assert_not_called()
        console_written()
        (line,) = log.getvalue().splitlines()
        self.assertTrue(
            line.endswith(
                f" Error · cannot write the serve record {record}: "
                "No such file or directory"
            ),
            line,
        )
        self.assertNotIn("Ready · ", output.getvalue())
        self.assertEqual(
            json.loads((directory / "moved/s.json").read_text()),
            {"pid": 4242, "phase": "loading"},
        )

    def test_main_wires_allowed_origins_and_warns_without_a_key(self):
        warning = mock.call(
            "Warning · --allowed-origin '*' without --api-key lets every web "
            "page open in a browser that reaches this server use it",
            error=True,
        )
        for origins, key, warned in (
            ([("tauri", "localhost", None)], None, False),
            ([ANY_ORIGIN], None, True),
            ([ANY_ORIGIN], "key", False),
        ):
            with self.subTest(origins=origins, key=key):
                status, server, _ = self.main_started(
                    main_args(allowed_origin=origins, api_key=key)
                )
                self.assertEqual(server.kwargs["allowed_origins"], origins)
                self.assertIs(warning in status, warned)

    def test_main_warns_when_listening_beyond_this_mac_without_a_key(self):
        # Where the server it bound is reached beyond this Mac
        # (FrontendServer.local_only) and no key guards it.
        for local, key, warned in (
            (True, None, False),
            (False, None, True),
            (False, "key", False),
        ):
            with self.subTest(local=local, key=key):
                status, _, _ = self.main_started(
                    main_args(host="0.0.0.0", api_key=key),
                    mock.Mock(server_port=8000, local_only=local),
                )
                warning = mock.call(
                    "Warning · --host 0.0.0.0 without --api-key lets any device "
                    "that can reach this server use it",
                    error=True,
                )
                self.assertIs(warning in status, warned)

    def test_main_raises_a_queue_size_below_the_lanes_with_a_warning(self):
        # A --queue-size below --max-concurrent-requests admits the lanes, in
        # the runtime's pending limit and the server's capacity alike, and
        # the start says so; auto and a size at or above the lanes start as
        # they are, without the warning.
        for queue, lanes, admitted in (
            (3, 4, 4),
            (32, 64, 64),
            (4, 4, 4),
            (64, 8, 64),
            (None, 8, 32),
            (None, 64, 128),
        ):
            with self.subTest(queue=queue, lanes=lanes):
                status, server, runtime = self.main_started(
                    main_args(queue_size=queue, max_concurrent_requests=lanes)
                )
                self.assertEqual(runtime.kwargs["pending_limit"], admitted)
                self.assertEqual(server.kwargs["request_capacity"], admitted)
                warnings = [
                    line
                    for line in status
                    if line.args[0].startswith("Warning · --queue-size")
                ]
                raised = queue is not None and queue < lanes
                self.assertEqual(
                    warnings,
                    [
                        mock.call(
                            f"Warning · --queue-size {queue} admits fewer "
                            f"requests than --max-concurrent-requests {lanes} "
                            f"runs; it admits {admitted}",
                            error=True,
                        )
                    ]
                    if raised
                    else [],
                )

    def test_main_cleans_up_when_native_startup_fails_after_reserved_bind(self):
        args = main_args(max_context=128, max_memory=32 * 1024**3)
        runtime = mock.Mock()
        runtime.wait_ready.side_effect = api.engine_runtime.EngineUnhealthy("late")
        backend = mock.Mock()
        server = mock.Mock()
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained", return_value=object()
            ),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ),
            mock.patch.object(api, "NativeBackend", return_value=backend),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        server.server_bind.assert_called_once_with()
        server.server_activate.assert_not_called()
        server.server_close.assert_called_once_with()
        backend.close.assert_called_once()
        console_written()
        self.assertIn("Error · late", stderr.getvalue())

    def test_main_stops_the_engine_it_started_for_an_unservable_chat_template(self):
        """The engine starts before the tokenizer loads, so that it reads its
        weights meanwhile; a tokenizer whose template the server cannot serve
        stops it and reports the template's error, in the record once the
        engine has stopped, whose warm-up would otherwise record over it."""
        server = mock.Mock()
        order = []
        runtime = mock.Mock()
        runtime.start.side_effect = lambda: order.append("engine start")
        runtime.close.side_effect = lambda: order.append("engine close")

        def tokenizer(*_, **__):
            order.append("tokenizer")
            return SimpleNamespace(chat_template=None)

        with (
            mock.patch.object(api, "parse_args", return_value=main_args()),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained", side_effect=tokenizer
            ),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(
                api.serve_record,
                "failed",
                side_effect=lambda *_: order.append("failure recorded"),
            ),
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        self.assertEqual(
            order, ["engine start", "tokenizer", "engine close", "failure recorded"]
        )
        runtime.wait_ready.assert_not_called()
        server.server_activate.assert_not_called()
        server.server_close.assert_called_once_with()
        console_written()
        self.assertIn(
            "Error · the tokenizer defines no chat template", stderr.getvalue()
        )

    def test_an_engine_that_fails_while_the_tokenizer_loads_reports_its_error(self):
        """The engine started first fails while the server loads its
        tokenizer: the start reports the engine's error once, from the one
        engine it started, and serves nothing."""
        message = "--max-context 1000000 exceeds what this Mac's memory allows"
        failed = native_wire.StartFailedEvent(
            native_wire.StartFailureKind.CONTEXT_BUDGET,
            native_wire.ShortfallBound.DEVICE_MEMORY,
            0,
            0,
            790_521,
            message.encode(),
        )
        factory = FakeFactory(initial_output=native_peer.serialize_event(failed))
        runtimes = []
        multiplexed = api.engine_runtime.MultiplexedRuntime

        def runtime(*_, **__):
            runtimes.append(multiplexed(process_factory=factory))
            return runtimes[-1]

        def tokenizer(*_, **__):
            # The engine's failure has ended its start before the server
            # waits for it.
            self.assertTrue(runtimes[0]._startup_attempt.event.wait(5))
            return object()

        server = mock.Mock()
        with (
            mock.patch.object(api, "parse_args", return_value=main_args()),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained", side_effect=tokenizer
            ),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", side_effect=runtime
            ),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        self.assertEqual(len(factory.processes), 1)
        server.server_activate.assert_not_called()
        console_written()
        self.assertEqual(stderr.getvalue().count(f"Error · {message}"), 1)

    def test_main_rejects_port_conflict_before_loading_or_starting_native(self):
        args = main_args(port=8000)
        server = mock.Mock()
        server.server_bind.side_effect = OSError(48, "Address already in use")
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained"
            ) as tokenizer,
            mock.patch.object(api.engine_runtime, "MultiplexedRuntime") as runtime,
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        tokenizer.assert_not_called()
        runtime.assert_not_called()
        server.server_activate.assert_not_called()
        server.server_close.assert_called_once_with()
        console_written()
        self.assertIn("Address already in use", stderr.getvalue())

    def test_main_holds_and_serves_the_assembly_its_model_directory_names(self):
        models = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        served = models / ".resolved/assembly"
        served.mkdir(parents=True)
        (served / "model.json").write_text("{}")
        (served / "draft").mkdir()
        (served / "draft/config.json").write_text('{"vocab_size": 248320}')
        link = models / "owner/model"
        link.parent.mkdir()
        link.symlink_to(served, target_is_directory=True)
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        held = []

        def start(command, **options):
            # Installations remove no assembly a server holds.
            held.append(api.assembly.is_held(served))
            return runtime

        with (
            mock.patch.object(
                api, "parse_args", return_value=main_args(model_root=str(link))
            ),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained", return_value=object()
            ) as tokenizer,
            # The record names the family the model was installed as, whose
            # sampling requests get unless they name their own.
            mock.patch.object(
                api.assembly,
                "family",
                return_value=dataclasses.replace(
                    families.named("Qwen3.8-27B"),
                    sampling=families.SamplingDefaults(0.7, 0.8, 40),
                ),
            ),
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END),
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", side_effect=start
            ) as runtime_type,
            mock.patch.object(api, "NativeBackend"),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "Frontend") as frontend,
            mock.patch.object(
                api, "FrontendServer", return_value=mock.Mock(server_port=8000)
            ),
            mock.patch.object(api.signal, "signal"),
            mock.patch.object(api, "print_status"),
        ):
            api.main()
        self.assertEqual(held, [True])
        # The tokenizer and every engine, a relaunched one too, are the
        # assembly's the link named, wherever the link points later.
        tokenizer.assert_called_once_with(
            served / "tokenizer",
            local_files_only=True,
            trust_remote_code=False,
            fix_mistral_regex=False,
        )
        command = runtime_type.call_args.args[0]
        relaunch = runtime_type.call_args.kwargs["relaunch_command"]
        self.assertEqual(command[2], str(served))
        self.assertEqual(relaunch(runtime.capabilities)[2], str(served))
        self.assertEqual(
            frontend.call_args.kwargs["sampling_defaults"],
            {"temperature": 0.7, "top_p": 0.8, "top_k": 40},
        )

    def test_main_refuses_a_directory_that_names_no_prepared_model(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        models = root / "models"
        (models / ".resolved").mkdir(parents=True)
        (models / ".resolved/file").touch()
        (models / "owner").mkdir()
        (models / "owner/model").symlink_to(models / ".resolved/collected")
        gone = "names no model Splash prepared: prepare the model again"
        for directory, refusal in (
            # A directory Splash did not prepare.
            (root, "is not a model directory Splash prepared"),
            # One a later preparation collected, and a selection link to it.
            (models / ".resolved/collected", gone),
            (models / "owner/model", gone),
            # A file in its place, and one in a models directory since removed.
            (models / ".resolved/file", gone),
            (root / "removed/.resolved/collected", gone),
        ):
            with self.subTest(directory=str(directory.relative_to(root))):
                self.assertIn(f"Error · {directory} {refusal}", self.refusal(directory))

    def test_main_refuses_a_model_directory_it_cannot_hold(self):
        # Holding takes the installation lock of the models directory, which
        # the server must be able to write. A lock it cannot open is no
        # failure to start the HTTP server, whose socket is already bound.
        models = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        served = models / ".resolved/assembly"
        served.mkdir(parents=True)
        (served / "model.json").write_text("{}")
        lock = models / ".install.lock"
        refusal = (
            f"Error · cannot hold {served} in {models}: "
            f"[Errno 13] Permission denied: '{lock}'"
        )
        # A read-only lock.
        lock.touch(mode=0o444)
        self.assertIn(refusal, self.refusal(served))
        # None, in a read-only models directory.
        lock.unlink()
        models.chmod(0o555)
        self.addCleanup(models.chmod, 0o755)
        self.assertIn(refusal, self.refusal(served))

    def refusal(self, directory):
        """What main reports on stderr when it refuses to serve directory,
        before it loads a tokenizer or starts an engine."""
        server = mock.Mock()
        with (
            mock.patch.object(
                api, "parse_args", return_value=main_args(model_root=str(directory))
            ),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained"
            ) as tokenizer,
            mock.patch.object(api.engine_runtime, "MultiplexedRuntime") as runtime,
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stdout", new_callable=io.StringIO),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        tokenizer.assert_not_called()
        runtime.assert_not_called()
        server.server_close.assert_called_once_with()
        console_written()
        return stderr.getvalue()


class CustomTemplateStartupTests(unittest.TestCase):
    """main()'s custom chat template, the file --chat-template-file names,
    read before the tokenizer and the engine."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def template(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def start(self, args):
        """main() on args up to serving: the ChatTemplates, tokenizer and
        runtime types it called, and its status lines."""
        runtime = mock.Mock()
        runtime.capabilities = engine_ready(131072)
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            unprepared_hold(),
            mock.patch.object(api, "load_thinking_key", return_value=None),
            mock.patch.object(
                transformers.AutoTokenizer, "from_pretrained", return_value=object()
            ) as tokenizer,
            mock.patch.object(api, "validate_tokenizer"),
            mock.patch.object(api, "check_capabilities"),
            mock.patch.object(api, "ChatTemplates", **NO_THINKING_END) as templates,
            mock.patch.object(
                api.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ) as runtime_type,
            mock.patch.object(api, "NativeBackend"),
            mock.patch.object(api, "ConstraintFactory"),
            mock.patch.object(api, "Frontend"),
            mock.patch.object(
                api, "FrontendServer", return_value=mock.Mock(server_port=8000)
            ),
            mock.patch.object(api.signal, "signal"),
            mock.patch.object(api, "print_status") as status,
            contextlib.suppress(SystemExit),
        ):
            api.main()
        return templates, tokenizer, runtime_type, status

    def file_lines(self, status):
        return [
            entry.args[0]
            for entry in status.call_args_list
            if entry.args[0].startswith("Chat template file")
        ]

    def test_a_template_file_is_rendered_with(self):
        data = b"{% for m in messages %}{{ m.content }}{% endfor %}\n"
        path = self.template("custom template.jinja", data)
        templates, tokenizer, _, status = self.start(main_args(chat_template_file=path))
        templates.assert_called_once_with(
            tokenizer.return_value, override=data.decode(), opens_own_message=False
        )
        self.assertEqual(self.file_lines(status), [f"Chat template file · {path}"])
        # Without one, the tokenizer's templates, and no line.
        templates, tokenizer, _, status = self.start(main_args())
        templates.assert_called_once_with(
            tokenizer.return_value, override=None, opens_own_message=False
        )
        self.assertEqual(self.file_lines(status), [])

    def test_a_template_file_it_cannot_use_stops_startup_first(self):
        # Before the tokenizer loads and the engine starts, and with no
        # fallback to the model's own templates.
        for name, path, refusal in (
            (
                "an absent file",
                self.root / "absent.jinja",
                "cannot read the chat template .*absent.jinja: No such file",
            ),
            (
                "a directory",
                self.root,
                "cannot read the chat template .*: Is a directory",
            ),
            (
                "a file that is not UTF-8",
                self.template("bad.jinja", b"\xff"),
                "bad.jinja is not UTF-8",
            ),
        ):
            with self.subTest(name):
                templates, tokenizer, runtime_type, status = self.start(
                    main_args(chat_template_file=path)
                )
                self.assertRegex(
                    status.call_args_list[-1].args[0], "^Error · .*" + refusal
                )
                tokenizer.assert_not_called()
                templates.assert_not_called()
                runtime_type.assert_not_called()


if __name__ == "__main__":
    unittest.main()
