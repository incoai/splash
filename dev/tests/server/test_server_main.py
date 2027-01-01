import contextlib
import dataclasses
import io
import json
import math
import os
import signal
import socket
import subprocess
import sys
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


def ready_runtime(window=131072, **capabilities):
    """A runtime whose engine is Ready with these capabilities."""
    ready = dataclasses.replace(engine_ready(window), **capabilities)
    return mock.Mock(capabilities=ready, gpu_share=None)


@contextlib.contextmanager
def starting(args, engine=None, family="Qwen3.8-27B", real=(), **stand_ins):
    """What main() builds as mocks or `stand_ins`, but for the `real` names."""
    named = {
        "parse_args": {"return_value": args},
        "load_thinking_key": {"return_value": None},
        "validate_tokenizer": {},
        "check_capabilities": {},
        "ChatTemplates": NO_THINKING_END,
        "NativeBackend": {},
        "ConstraintFactory": {},
        "Frontend": {},
        "FrontendServer": {"return_value": mock.Mock(server_port=8000)},
        "print_status": {},
    }
    others = {
        "tokenizer": (transformers.AutoTokenizer, "from_pretrained"),
        "runtime": (api.engine_runtime, "MultiplexedRuntime"),
        "signal": (api.signal, "signal"),
        "getpid": (api.os, "getpid"),
    }
    stand_ins = {
        "runtime": {"return_value": engine or ready_runtime()},
        "getpid": {"return_value": 4242},
    } | stand_ins
    with contextlib.ExitStack() as stack:
        if "hold" not in real:
            stack.enter_context(unprepared_hold(family))
        for name in {*named, *others}.difference(real):
            target = others.get(name, (api, name))
            keywords = stand_ins.get(name, named.get(name, {}))
            stack.enter_context(mock.patch.object(*target, **keywords))
        yield


class ServerMainTests(unittest.TestCase):
    def test_sigterm_uses_the_normal_main_cleanup_path(self):
        # Without a drain (--shutdown-timeout 0), as before drains existed.
        args = main_args(shutdown_timeout=0)
        runtime = ready_runtime(262144)
        backend, server = mock.Mock(), mock.Mock(server_port=8000)
        handlers = {}
        order = []
        closing_handlers = []

        def install(signum, handler):
            handlers[signum] = handler
            if handler is not api._interrupt:
                self.assertIn(signum, (signal.SIGTERM, signal.SIGINT))
                if handler is not signal.SIG_IGN:
                    self.assertEqual(signum, signal.SIGINT)
            return signal.SIG_DFL

        def close_backend():
            closing_handlers.append(dict(handlers))
            # The server stops accepting before the engine's stop, which can take seconds.
            self.assertTrue(server.socket.close.called)

        def serve():
            self.assertEqual(set(handlers), {signal.SIGTERM, signal.SIGINT})
            handlers[signal.SIGTERM](signal.SIGTERM, None)

        def bind(*_, **__):
            order.append("bind")
            return server

        backend.close.side_effect = close_backend
        runtime.wait_ready.side_effect = lambda: order.append("runtime") or True
        server.serve_forever.side_effect = serve
        with starting(
            args,
            runtime,
            NativeBackend={"return_value": backend},
            FrontendServer={"side_effect": bind},
            signal={"side_effect": install},
        ):
            api.main()
            runtime_type = api.engine_runtime.MultiplexedRuntime
            tokenizer = transformers.AutoTokenizer.from_pretrained.return_value
            api.NativeBackend.assert_called_once_with(
                runtime,
                tokenizer,
                request_logger=diagnostics.print_request,
                thinking_end=None,
            )
            # No --request-timeout, no deadline.
            self.assertEqual(api.Frontend.call_args.args[3], math.inf)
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
        # Each relaunch takes the first engine's context and the GPU share set last.
        relaunch_command = runtime_type.call_args.kwargs["relaunch_command"]
        for share, options in ((None, []), (75, ["--gpu-share", "75"])):
            runtime.gpu_share = share
            self.assertEqual(
                relaunch_command(engine_ready(61433)),
                [*command, *options, "--relaunch-context", "61433"],
            )
        runtime.wait_ready.assert_called_once_with()
        server.serve_forever.assert_called_once()
        server.server_close.assert_called_once()
        backend.close.assert_called_once()
        self.assertEqual(order, ["bind", "runtime"])

    def recorded(self):
        """A serve record in a directory of the test's."""
        return Path(self.enterContext(tempfile.TemporaryDirectory())) / "s.json"

    def refused(self, record, *arguments, ends=SystemExit, **options):
        """The failure a start of main() records, where it ends with `ends`."""
        with starting(*arguments, **options), self.assertRaises(ends):
            api.main()
        return json.loads(record.read_text())["failure"]

    def main_started(self, args, server=None):
        """main() up to serving: its status lines, and its server's and runtime's calls."""
        server = server or mock.Mock(server_port=8000)
        with starting(args, FrontendServer={"return_value": server}):
            api.main()
            return (
                api.print_status.call_args_list,
                api.FrontendServer.call_args,
                api.engine_runtime.MultiplexedRuntime.call_args,
            )

    def test_a_first_stop_signal_drains_and_a_second_stops_at_once(self):
        # Running requests finish within --shutdown-timeout, new ones get 503.
        for second in (False, True):
            with self.subTest(second_signal=second):
                runtime = ready_runtime()
                backend, server = mock.Mock(), mock.Mock(server_port=8000)
                handlers = {}
                serving = []
                backend.drain.return_value = 1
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
                    starting(
                        main_args(shutdown_timeout=4.5),
                        runtime,
                        real=["print_status"],
                        NativeBackend={"return_value": backend},
                        FrontendServer={"return_value": server},
                        signal={"side_effect": handlers.__setitem__},
                    ),
                    mock.patch("sys.stdout", new_callable=io.StringIO) as output,
                ):
                    api.main()
                    # The drain's last line is written after it ends serving.
                    console_written()
                self.assertEqual(serving, [0, 1])
                if not second:
                    backend.drain.assert_called_once_with(4.5)
                    for line in (
                        "Stopping · running requests get up to 4.5 s to finish",
                        "Stopping · 1 request still running after 4.5 s end now",
                    ):
                        self.assertIn(line, output.getvalue())
                backend.close.assert_called_once()
                server.server_close.assert_called_once()
                runtime.kill.assert_not_called()

    def test_main_takes_vision_from_the_ready_event(self):
        for vision in (True, False):
            with (
                self.subTest(vision=vision),
                starting(main_args(), ready_runtime(vision=vision)),
            ):
                api.main()
                templates = api.ChatTemplates.return_value
                self.assertIs(
                    api.Frontend.call_args.kwargs["chat_templates"], templates
                )
                templates.describe.assert_called_once_with()
                api.print_status.assert_any_call(
                    f"Chat template · {templates.describe.return_value}"
                )
                api.print_status.assert_any_call(
                    f"Ready · test-model · context 128K{'' if vision else ' · text only'}"
                    " · http://127.0.0.1:8000"
                )

    def test_main_serves_the_context_the_engine_announces(self):
        """The engine is authoritative for its context."""
        replies = Path("0123456789abcdef", "splash-replies")
        for max_context, window, context in (
            (1010000, 1010000, "1,010,000"),
            (None, 262144, "256K"),
        ):
            runtime = ready_runtime(window, replies_file=replies)
            with (
                self.subTest(max_context=max_context),
                starting(main_args(max_context=max_context), runtime),
            ):
                api.main()
                api.print_status.assert_any_call(
                    f"Ready · test-model · context {context} · text only"
                    " · http://127.0.0.1:8000"
                )
                turns = api.Frontend.return_value.prompt_tokenizer.turns
                self.assertEqual(turns.persist.call_args.args[0](), replies)

    def test_main_checks_the_tokenizer_against_the_engines_ready(self):
        """Its stop texts must be the engine's stop tokens."""
        record = self.recorded()
        tokenizer = mock.Mock(eos_token_id=248046)
        tokenizer.get_vocab.return_value = {"<|im_end|>": 248046, "x": 1}
        tokenizer.encode.side_effect = lambda text, **_: {
            "<|endoftext|>": [248045],
            "<|im_end|>": [248046],
        }[text]
        failure = self.refused(
            record,
            main_args(serve_record=record),
            real=["check_capabilities"],
            tokenizer={"return_value": tokenizer},
        )
        message = (
            "the tokenizer encodes the stop texts ('<|endoftext|>', "
            "'<|im_end|>') as tokens (248045, 248046), but the native model "
            "stops at (248044, 248046)"
        )
        self.assertEqual(failure, {"kind": "model", "message": message})

    def test_every_failed_start_records_its_kind(self):
        """A record that cannot be written does not replace the failure."""
        for fault, ends, kind, message in (
            (
                {"tokenizer": {"side_effect": KeyError("added_tokens")}},
                SystemExit,
                "model",
                "cannot load the tokenizer of test-model: KeyError: 'added_tokens'",
            ),
            (
                {"check_capabilities": {"side_effect": AttributeError("vision")}},
                AttributeError,
                "internal",
                "AttributeError: vision",
            ),
            (
                {"FrontendServer": {"side_effect": OSError(48, "Address in use")}},
                SystemExit,
                "port",
                "unable to start HTTP server: [Errno 48] Address in use",
            ),
        ):
            record = self.recorded()
            with self.subTest(kind=kind):
                args = main_args(serve_record=record)
                failure = self.refused(record, args, ends=ends, **fault)
                self.assertEqual(failure, {"kind": kind, "message": message})
                gone = record.parent / "gone/s.json"
                with (
                    starting(
                        main_args(serve_record=gone), real=["print_status"], **fault
                    ),
                    mock.patch("sys.stderr", io.StringIO()) as log,
                    self.assertRaises(ends) as ended,
                ):
                    api.main()
                if ends is SystemExit:
                    self.assertEqual(ended.exception.code, 1)
                console_written()
                self.assertIn(
                    f"Warning · cannot write the serve record {gone}: "
                    "No such file or directory",
                    log.getvalue(),
                )

    def test_a_start_writes_its_serve_record(self):
        """Loading, warming with the steps done, then the failure's class and numbers."""
        record = self.recorded()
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
            (api.engine_runtime.EngineStartFailed(event), failure),
            (
                api.engine_runtime.EngineUnhealthy("native protocol reached EOF"),
                {"kind": "internal", "message": "native protocol reached EOF"},
            ),
            (
                api.ModelError("the model has no chat template"),
                {"kind": "model", "message": "the model has no chat template"},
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
                with starting(main_args(serve_record=record), runtime):
                    with self.assertRaises(SystemExit):
                        api.main()
                    # The console says it too, for a start the app does not follow.
                    api.print_status.assert_any_call("Warming up · 3 of 9 steps")
                self.assertEqual(phases, [{"pid": 4242, "phase": "loading"}, warming])
                self.assertEqual(
                    json.loads(record.read_text()),
                    {"pid": 4242, "phase": "failed", "failure": written},
                )
                self.assertEqual(list(record.parent.iterdir()), [record])

    def test_the_engines_refusals_before_it_plans_reach_the_serve_record(self):
        """From build/splash itself, with the words it reported."""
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
                failure = self.refused(
                    record, args, runtime, real=["check_capabilities"]
                )
                self.assertEqual(failure["kind"], kind)
                self.assertIn(names, failure["message"])
                self.assertIn(
                    f"error: {failure['message']}", stderr.read_text().splitlines()
                )

    def test_a_start_names_the_loop_adapter_it_serves_and_its_passes(self):
        """By the name it was given; a Hub one serves from its folder in the cache."""
        adapter = api.ROOT / "dev/tests/fixtures/loop-adapter"
        named = api.serve_options.HubLoopAdapter("owner/looped", "mlx/default_t3")
        for loop_adapter in (adapter, named):
            args = main_args(loop_adapter=loop_adapter)
            with (
                self.subTest(loop_adapter=str(loop_adapter)),
                starting(args),
                mock.patch.object(
                    api.hub, "loop_adapter_folder", return_value=adapter
                ) as folder,
            ):
                api.main()
                folder.assert_called_once_with(loop_adapter)
                self.assertEqual(args.loop_adapter, adapter)
                api.print_status.assert_any_call(
                    f"Loop adapter · {loop_adapter}, 3 passes"
                )

    def test_a_loop_manifest_names_its_passes_as_a_whole_number(self):
        """A boolean, which JSON tells apart from a number, names no count."""
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        manifest = folder / api.serve_options.LOOP_ADAPTER_FILES[0]
        for passes, named in ((3, 3), (True, None), (3.0, None), ("3", None)):
            with self.subTest(passes=passes):
                manifest.write_text(json.dumps({"num_passes": passes}))
                self.assertEqual(api._loop_passes(folder), named)

    def test_an_effort_for_every_request_needs_a_model_that_takes_one(self):
        """Before the tokenizer loads."""
        record = self.recorded()
        args = main_args(serve_record=record, reasoning_effort="none")
        unread = AssertionError("the tokenizer was loaded")
        failure = self.refused(
            record, args, family="Flint", tokenizer={"side_effect": unread}
        )
        message = (
            "--reasoning-effort cannot set how test-model reasons: a Flint model "
            "decides each turn whether to reason, whatever effort its prompt names"
        )
        self.assertEqual(failure, {"kind": "configuration", "message": message})
        with starting(args):
            api.main()
            self.assertEqual(api.Frontend.call_args.kwargs["reasoning_effort"], "none")

    def test_a_video_s_frames_are_served_within_the_pixel_cap(self):
        """Under a lower cap a frame takes fewer tokens."""
        for args, tokens, staged in (
            (main_args(), 256, "1445068800"),
            (main_args(max_image_pixels=65536), 16, "90316800"),
        ):
            with (
                self.subTest(max_image_pixels=args.max_image_pixels),
                starting(args, family="Muse-Glimmer-1.5-30B"),
            ):
                api.main()
                served = api.Frontend.call_args.kwargs["video_format"]
                command = api.engine_runtime.MultiplexedRuntime.call_args.args[0]
                self.assertEqual(served.frame_tokens, tokens)
                self.assertEqual(
                    command[command.index("--max-video-bytes") + 1], staged
                )

    def test_a_client_that_connects_while_the_engine_loads_waits_for_ready(self):
        """macOS answers no client of a socket that is bound but does not listen."""
        real, made, served = api.FrontendServer, [], []

        def make(*args, **options):
            made.append(real(*args, **options))
            return made[0]

        def load():
            client = socket.create_connection(made[0].server_address, timeout=2)
            self.addCleanup(client.close)
            return True

        def serve(server):
            connection, _ = server.get_request()
            connection.close()
            served.append(server)

        runtime = ready_runtime()
        runtime.wait_ready.side_effect = load
        with (
            starting(main_args(port=0), runtime, FrontendServer={"side_effect": make}),
            mock.patch.object(real, "serve_forever", serve),
        ):
            api.main()
        self.assertEqual(served, made)

    def test_a_server_that_stops_restarting_its_engine_exits_saying_why(self):
        """With EX_UNAVAILABLE, so that launchd's KeepAlive or the app sees it end."""
        record = self.recorded()
        event = native_wire.StartFailedEvent(
            native_wire.StartFailureKind.CONFIGURATION,
            native_wire.ShortfallBound.DEVICE_MEMORY,
            *(0, 0, 0),
            b"--kv-format bf16 is refused",
        )

        def refuse():
            raise api.engine_runtime.EngineStartFailed(event)

        def serve(fail):
            fail()
            time.sleep(5)
            self.fail("still serving after its engine stopped")

        with (
            self.relaunching(record, serve, refuse) as (runtime, server, console),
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

    @contextlib.contextmanager
    def relaunching(self, record, serve, relaunch=lambda: None):
        """main() over a real backend, whose engine `serve(fail)` may fail."""
        keep_stop_signals(self)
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
        with (
            starting(
                main_args(serve_record=record),
                runtime,
                real=["NativeBackend", "signal", "getpid"],
                FrontendServer={"return_value": server},
            ),
            mock.patch.object(backend_api, "print_status") as console,
        ):
            yield runtime, server, console

    def test_the_record_follows_a_relaunch(self):
        """Under the same pid."""
        record = self.recorded()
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

        with self.relaunching(record, serve, lambda: phases.append(read())):
            api.main()
        ready = {"pid": os.getpid(), "phase": "ready"}
        self.assertEqual(phases, [ready, golden | {"pid": os.getpid()}, ready])
        self.assertEqual(list(record.parent.iterdir()), [record])

    def test_a_ready_server_serves_on_when_its_record_cannot_be_written(self):
        """A warning line, and nothing more."""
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

        with self.relaunching(record, serve, relaunched.set):
            api.main()
        self.assertEqual(
            [line.split(" ", 2)[2] for line in log.getvalue().splitlines()],
            [warning.strip()] * 2,
        )
        self.assertEqual(
            json.loads((directory / "moved/s.json").read_text()),
            {"pid": os.getpid(), "phase": "ready"},
        )

    def test_a_server_whose_ready_record_cannot_be_written_ends_before_serving(self):
        """The app would wait on it."""
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (directory / "run").mkdir()
        record = directory / "run/s.json"
        runtime = ready_runtime()
        runtime.wait_ready.side_effect = lambda: (directory / "run").rename(
            directory / "moved"
        )
        with (
            starting(main_args(serve_record=record), runtime, real=["print_status"]),
            mock.patch("sys.stdout", io.StringIO()) as output,
            mock.patch("sys.stderr", io.StringIO()) as log,
        ):
            with self.assertRaises(SystemExit) as ended:
                api.main()
            api.FrontendServer.return_value.serve_forever.assert_not_called()
            console_written()
        self.assertEqual(ended.exception.code, 1)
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
        # Where the server is reached beyond this Mac and no key guards it.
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
        # In the runtime's pending limit and the server's capacity alike.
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

    def test_main_stops_the_engine_it_started_for_an_unservable_chat_template(self):
        """The record is written last: the engine's warm-up would write it."""
        order = []
        runtime = mock.Mock()
        runtime.start.side_effect = lambda: order.append("engine start")
        runtime.close.side_effect = lambda: order.append("engine close")

        def tokenizer(*_, **__):
            order.append("tokenizer")
            return SimpleNamespace(chat_template=None)

        with (
            starting(
                main_args(),
                runtime,
                real=["ChatTemplates", "NativeBackend"],
                tokenizer={"side_effect": tokenizer},
            ),
            mock.patch.object(
                api.serve_record,
                "failed",
                side_effect=lambda *_: order.append("failure recorded"),
            ),
        ):
            with self.assertRaisesRegex(SystemExit, "1"):
                api.main()
            api.FrontendServer.return_value.server_close.assert_called_once_with()
            api.print_status.assert_called_with(
                "Error · the tokenizer defines no chat template", error=True
            )
        self.assertEqual(
            order, ["engine start", "tokenizer", "engine close", "failure recorded"]
        )
        runtime.wait_ready.assert_not_called()

    def test_an_engine_that_fails_while_the_tokenizer_loads_reports_its_error(self):
        message = "--max-context 1000000 exceeds what this Mac's memory allows"
        failed = native_wire.StartFailedEvent(
            native_wire.StartFailureKind.CONTEXT_BUDGET,
            native_wire.ShortfallBound.DEVICE_MEMORY,
            *(0, 0, 790_521),
            message.encode(),
        )
        factory = FakeFactory(initial_output=native_peer.serialize_event(failed))
        runtime = api.engine_runtime.MultiplexedRuntime(process_factory=factory)

        def tokenizer(*_, **__):
            # The engine's failure has ended its start before the server waits for it.
            self.assertTrue(runtime._startup_attempt.event.wait(5))
            return object()

        with starting(
            main_args(),
            runtime,
            real=["NativeBackend", "check_capabilities"],
            tokenizer={"side_effect": tokenizer},
        ):
            with self.assertRaisesRegex(SystemExit, "1"):
                api.main()
            lines = [call.args[0] for call in api.print_status.call_args_list]
        self.assertEqual(len(factory.processes), 1)
        self.assertEqual(lines.count(f"Error · {message}"), 1)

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
        runtime = ready_runtime()
        held = []

        def start(command, **options):
            # Installations remove no assembly a server holds.
            held.append(api.assembly.is_held(served))
            return runtime

        # The model's family, whose sampling requests get unless they name their own.
        family = dataclasses.replace(
            families.named("Qwen3.8-27B"),
            sampling=families.SamplingDefaults(0.7, 0.8, 40),
        )
        with (
            starting(
                main_args(model_root=str(link)),
                real=["hold"],
                runtime={"side_effect": start},
            ),
            mock.patch.object(api.assembly, "family", return_value=family),
            mock.patch.object(api.assembly, "target") as target,
        ):
            api.main()
            tokenizer = transformers.AutoTokenizer.from_pretrained
            runtime_type = api.engine_runtime.MultiplexedRuntime
            frontend = api.Frontend
        self.assertEqual(held, [True])
        # Of the assembly the link named, wherever the link points later.
        tokenizer.assert_called_once_with(
            served / "tokenizer",
            local_files_only=True,
            trust_remote_code=False,
            fix_mistral_regex=False,
        )
        command = runtime_type.call_args.args[0]
        relaunch = runtime_type.call_args.kwargs["relaunch_command"]
        self.assertEqual(command[2], str(served))
        target.assert_called_once_with(served, "original")
        self.assertIs(frontend.call_args.kwargs["target"], target.return_value)
        self.assertEqual(relaunch(runtime.capabilities)[2], str(served))
        self.assertEqual(
            frontend.call_args.kwargs["sampling_defaults"],
            {"temperature": 0.7, "top_p": 0.8, "top_k": 40, "min_p": 0.0},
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
        # Holding takes that directory's installation lock, which needs write access.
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
        """What main says when it refuses to serve directory."""
        with starting(main_args(model_root=str(directory)), real=["hold"]):
            with self.assertRaisesRegex(SystemExit, "1"):
                api.main()
            transformers.AutoTokenizer.from_pretrained.assert_not_called()
            api.engine_runtime.MultiplexedRuntime.assert_not_called()
            api.FrontendServer.return_value.server_close.assert_called_once_with()
            return api.print_status.call_args.args[0]


class CustomTemplateStartupTests(unittest.TestCase):
    """--chat-template-file, read before the tokenizer and the engine."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def template(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def start(self, args):
        """main() up to serving: its templates, tokenizer, runtime and lines."""
        with starting(args):
            with contextlib.suppress(SystemExit):
                api.main()
            return (
                api.ChatTemplates,
                transformers.AutoTokenizer.from_pretrained,
                api.engine_runtime.MultiplexedRuntime,
                api.print_status,
            )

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
            tokenizer.return_value,
            override=data.decode(),
            opens_own_message=False,
            efforts=(),
        )
        self.assertEqual(self.file_lines(status), [f"Chat template file · {path}"])
        # Without one, the tokenizer's templates, and no line.
        templates, tokenizer, _, status = self.start(main_args())
        templates.assert_called_once_with(
            tokenizer.return_value, override=None, opens_own_message=False, efforts=()
        )
        self.assertEqual(self.file_lines(status), [])

    def test_a_template_file_it_cannot_use_stops_startup_first(self):
        # Before the tokenizer loads, with no fallback to the model's templates.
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


class StoppedDownloadTests(unittest.TestCase):
    def test_a_stop_during_the_loop_adapters_download_ends_the_server(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        program = """
import runpy, threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
from dev.tests.server_fixtures import unprepared_hold
from install import hub

def stalled(adapter):
    download = ThreadPoolExecutor(1).submit(threading.Event().wait)
    print("downloading", flush=True)
    hub._interruptible(download.result)

with unprepared_hold(), mock.patch.object(hub, "loop_adapter_folder", stalled):
    runpy.run_module("server.server", run_name="__main__")
"""
        arguments = ["model", "--model", MODEL, "--port", "0"]
        arguments += ["--loop-adapter", "owner/loop:folder"]
        server = self.enterContext(
            subprocess.Popen(
                [sys.executable, "-c", program, *arguments],
                env=os.environ | {"HOME": folder.name},
                stdout=subprocess.PIPE,
                text=True,
            )
        )
        self.addCleanup(server.kill)
        self.assertIn("downloading\n", server.stdout)
        server.send_signal(signal.SIGTERM)
        self.assertEqual(server.wait(10), 0)


if __name__ == "__main__":
    unittest.main()
