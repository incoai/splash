import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from dev.tests import smoke_real
from server import chat_messages, chat_templates
from server.errors import APIError

VISION = ["text", "image", "pdf"]
MEDIA_PARTS = {
    "image_url": "image",
    "image": "image",
    "input_image": "image",
    "file": "PDF",
    "document": "PDF",
}
# A Qwen chat template's rendering of the later-system conversation.
IN_PLACE = (
    "<|im_start|>system\nYou are a terse assistant.<|im_end|>\n"
    "<|im_start|>user\nWhat is two plus two?<|im_end|>\n"
    "<|im_start|>assistant\nThe answer is four.<|im_end|>\n"
    "<|im_start|>system\nFrom now on answer in French.<|im_end|>\n"
    "<|im_start|>user\nWhat is three plus three?<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def media(body):
    """The modality of the first image or PDF part of a request, if any."""
    messages = body.get("messages") or body.get("input") or []
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content")
        for part in content if isinstance(content, list) else []:
            if part.get("type") in MEDIA_PARTS:
                return MEDIA_PARTS[part["type"]]
    return None


def refusal(modality, anthropic=False):
    """The body the server answers media with when it serves without vision."""
    try:
        chat_messages._require_vision(modality, False)
    except APIError as error:
        message = error.message
    if anthropic:
        return {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": message},
        }
    return {
        "error": {"message": message, "type": "invalid_request_error", "code": None}
    }


class FakeServer:
    """Answers smoke_real.request like a text-only or vision server; records
    each request."""

    def __init__(
        self,
        modalities=VISION,
        later_system="native",
        prompt=IN_PLACE,
        reasoning_switch=True,
    ):
        self.modalities = modalities
        self.later_system = later_system
        self.prompt = prompt
        self.reasoning_switch = reasoning_switch
        self.requests = {"submitted": 3, "cancelled": 0, "failed": 0}
        self.calls = []
        self.refuse = True

    def status(self):
        return {
            "vision": "image" in self.modalities,
            "input_modalities": self.modalities,
            "reasoning_switch": self.reasoning_switch,
            "chat_template": {"later_system": self.later_system},
            "requests": dict(self.requests),
            "cache": {"reused_tokens": 0},
            "transport": {"restarts": 0},
        }

    def __call__(self, port, method, path, body=None, *, timeout=60):
        self.calls.append((method, path, body))
        if path == "/v1/models":
            return 200, {
                "data": [{"id": "test-model", "input_modalities": self.modalities}]
            }
        if path == "/status":
            return 200, self.status()
        if path == "/apply-template":
            return 200, {"prompt": self.prompt}
        modality = media(body)
        if modality and "image" not in self.modalities and self.refuse:
            return 400, refusal(modality, path == "/v1/messages")
        self.requests["submitted"] += 1
        return 200, {
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        }


class SmokeRealTests(unittest.TestCase):
    def test_status_checks_selected_kv_format(self):
        for format, quantization, scale_type in (
            ("int8", "symmetric_int8", "float32"),
            ("bf16", "none", "none"),
            ("nvfp4", "e2m1_block16", "float8_e4m3"),
            ("q4_gs32_zpf16", "affine_int4_group32", "float16"),
        ):
            kv = {
                "format": format,
                "quantization": quantization,
                "scale_type": scale_type,
            }
            status = {
                "ready": True,
                "metal": {"healthy": True},
                "transport": {"restarts": 0},
                "identity": {"cache": {"block_tokens": 32}, "kv": kv},
            }
            smoke_real.validate_status(status, format)
            with self.assertRaises(smoke_real.SmokeFailure):
                smoke_real.validate_status(
                    status, "bf16" if format == "int8" else "int8"
                )
            for field, wrong in (
                (
                    "quantization",
                    "none" if quantization != "none" else "symmetric_int8",
                ),
                ("scale_type", "none" if scale_type != "none" else "float32"),
            ):
                with (
                    self.subTest(format=format, field=field),
                    mock.patch.dict(kv, {field: wrong}),
                    self.assertRaises(smoke_real.SmokeFailure),
                ):
                    smoke_real.validate_status(status, format)
        status["identity"] = {"cache": {"block_tokens": 32}}
        with self.assertRaises(smoke_real.SmokeFailure):
            smoke_real.validate_status(status)

    def test_server_paths_are_resolved_from_caller_directory(self):
        with TemporaryDirectory() as directory, contextlib.chdir(directory):
            model_root = Path("model root")
            binary = Path("native build/splash")
            for absolute in (False, True):
                with self.subTest(absolute=absolute):
                    arguments = SimpleNamespace(
                        model_root=model_root.resolve() if absolute else model_root,
                        binary=binary.resolve() if absolute else binary,
                        model="test-model",
                        max_context=None,
                        max_memory=None,
                        max_cache_disk=None,
                        ple_memory=None,
                        expert_memory=None,
                        verify_rows=None,
                        max_concurrent_requests=None,
                        max_image_pixels=None,
                        kv_format="bf16" if absolute else "int8",
                        cached_states="exact" if absolute else None,
                    )
                    with (
                        mock.patch.object(
                            smoke_real, "available_port", return_value=8000
                        ),
                        mock.patch.object(smoke_real.subprocess, "Popen") as popen,
                    ):
                        popen.return_value.poll.return_value = 0
                        server = smoke_real.RealServer(arguments)
                        try:
                            command = popen.call_args.args[0]
                            self.assertEqual(
                                command[command.index("--kv-format") + 1],
                                arguments.kv_format,
                            )
                            self.assertEqual(
                                command[command.index("--cached-states") + 1]
                                if "--cached-states" in command
                                else None,
                                arguments.cached_states,
                            )
                            self.assertEqual(
                                popen.call_args.kwargs["cwd"], smoke_real.ROOT
                            )
                            self.assertEqual(
                                command[1:4],
                                ["-m", "server.server", str(model_root.resolve())],
                            )
                            self.assertEqual(
                                command[command.index("--binary") + 1],
                                str(binary.resolve()),
                            )
                        finally:
                            server.close()

    @staticmethod
    def server_arguments():
        return SimpleNamespace(
            model_root=Path("/models/owner/model"),
            binary=Path("/build/splash"),
            model="test-model",
            max_context=None,
            max_memory=None,
            max_cache_disk="4G",
            ple_memory=None,
            expert_memory=None,
            verify_rows=None,
            max_concurrent_requests=None,
            max_image_pixels=None,
            kv_format="int8",
            cached_states=None,
        )

    @contextlib.contextmanager
    def server(self, **options):
        """A RealServer of server_arguments with these options, its process
        a mock."""
        with (
            mock.patch.object(smoke_real, "available_port", return_value=8000),
            mock.patch.object(smoke_real.subprocess, "Popen") as popen,
        ):
            popen.return_value.poll.return_value = 0
            server = smoke_real.RealServer(self.server_arguments(), **options)
            try:
                yield server
            finally:
                server.close()

    def test_a_persistent_cache_server_names_its_directory(self):
        for cache_dir in (None, Path("/tmp/cache")):
            with self.subTest(cache_dir=cache_dir), self.server(cache_dir=cache_dir):
                command = smoke_real.subprocess.Popen.call_args.args[0]
                self.assertEqual(command[command.index("--max-cache-disk") + 1], "4G")
                if cache_dir is None:
                    self.assertNotIn("--persistent-cache", command)
                else:
                    index = command.index("--persistent-cache")
                    self.assertEqual(
                        command[index + 1 : index + 3], ["--cache-dir", "/tmp/cache"]
                    )

    def test_ssd_streaming_options_reach_the_server(self):
        model = ["--model", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS"]
        parsed = smoke_real.parse_args(model)
        self.assertEqual((parsed.ple_memory, parsed.expert_memory), (None, None))
        parsed = smoke_real.parse_args(
            [*model, "--ple-memory", "2G", "--expert-memory", "16G"]
        )
        self.assertEqual((parsed.ple_memory, parsed.expert_memory), ("2G", "16G"))
        with self.server():
            command = smoke_real.subprocess.Popen.call_args.args[0]
            self.assertNotIn("--ple-memory", command)
            self.assertNotIn("--expert-memory", command)
        arguments = self.server_arguments()
        arguments.ple_memory, arguments.expert_memory = "2G", "16G"
        with (
            mock.patch.object(smoke_real, "available_port", return_value=8000),
            mock.patch.object(smoke_real.subprocess, "Popen") as popen,
        ):
            popen.return_value.poll.return_value = 0
            server = smoke_real.RealServer(arguments)
            try:
                command = popen.call_args.args[0]
                self.assertEqual(command[command.index("--ple-memory") + 1], "2G")
                self.assertEqual(command[command.index("--expert-memory") + 1], "16G")
            finally:
                server.close()

    def test_max_context_reaches_the_server(self):
        # Past the native window, the context the server serves with YaRN.
        model = ["--model", "mlx-community/Qwen3.8-27B-4bit"]
        self.assertIsNone(smoke_real.parse_args(model).max_context)
        self.assertEqual(
            smoke_real.parse_args([*model, "--max-context", "1010000"]).max_context,
            1010000,
        )
        with self.server():
            command = smoke_real.subprocess.Popen.call_args.args[0]
            self.assertNotIn("--max-context", command)
        arguments = self.server_arguments()
        arguments.max_context = 1010000
        with (
            mock.patch.object(smoke_real, "available_port", return_value=8000),
            mock.patch.object(smoke_real.subprocess, "Popen") as popen,
        ):
            popen.return_value.poll.return_value = 0
            server = smoke_real.RealServer(arguments)
            try:
                command = popen.call_args.args[0]
                self.assertEqual(command[command.index("--max-context") + 1], "1010000")
            finally:
                server.close()

    def test_verify_rows_reach_the_server(self):
        model = ["--model", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ4_XS"]
        self.assertIsNone(smoke_real.parse_args(model).verify_rows)
        for rows in ("auto", "all"):
            self.assertEqual(
                smoke_real.parse_args([*model, "--verify-rows", rows]).verify_rows,
                rows,
            )
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            smoke_real.parse_args([*model, "--verify-rows", "budget"])
        with self.server():
            command = smoke_real.subprocess.Popen.call_args.args[0]
            self.assertNotIn("--verify-rows", command)
        arguments = self.server_arguments()
        arguments.verify_rows = "all"
        with (
            mock.patch.object(smoke_real, "available_port", return_value=8000),
            mock.patch.object(smoke_real.subprocess, "Popen") as popen,
        ):
            popen.return_value.poll.return_value = 0
            server = smoke_real.RealServer(arguments)
            try:
                command = popen.call_args.args[0]
                self.assertEqual(command[command.index("--verify-rows") + 1], "all")
            finally:
                server.close()

    def test_lanes_reach_the_server(self):
        model = ["--model", "mlx-community/Qwen3.8-27B-4bit"]
        self.assertIsNone(smoke_real.parse_args(model).max_concurrent_requests)
        with self.server():
            command = smoke_real.subprocess.Popen.call_args.args[0]
            self.assertNotIn("--max-concurrent-requests", command)
        arguments = self.server_arguments()
        arguments.max_concurrent_requests = smoke_real.parse_args(
            [*model, "--max-concurrent-requests", "3"]
        ).max_concurrent_requests
        with (
            mock.patch.object(smoke_real, "available_port", return_value=8000),
            mock.patch.object(smoke_real.subprocess, "Popen") as popen,
        ):
            popen.return_value.poll.return_value = 0
            server = smoke_real.RealServer(arguments)
            try:
                command = popen.call_args.args[0]
                self.assertEqual(
                    command[command.index("--max-concurrent-requests") + 1], "3"
                )
            finally:
                server.close()

    def test_persistent_cache_scenario_needs_the_ssd_cache(self):
        model = ["--model", "mlx-community/Qwen3.8-27B-4bit"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            smoke_real.parse_args(
                [*model, "--persistent-cache", "--max-cache-disk", "0"]
            )
        for quota in ([], ["--max-cache-disk", "4G"]):
            with self.subTest(quota=quota):
                arguments = smoke_real.parse_args(
                    [*model, "--persistent-cache", *quota]
                )
                self.assertTrue(arguments.persistent_cache)
        self.assertFalse(smoke_real.parse_args(model).persistent_cache)

    def test_stop_requires_a_clean_exit(self):
        timeout = smoke_real.subprocess.TimeoutExpired("server", 60)
        for wait, error in (
            ({"return_value": 0}, None),
            ({"return_value": 1}, "status 1"),
            ({"side_effect": timeout}, "within 60 s"),
        ):
            with self.subTest(error=error), self.server() as server:
                server.process.wait.configure_mock(**wait)
                if error is None:
                    server.stop()
                else:
                    with self.assertRaisesRegex(smoke_real.SmokeFailure, error):
                        server.stop()
                server.process.send_signal.assert_called_once_with(
                    smoke_real.signal.SIGINT
                )

    @staticmethod
    def closed_cache(root):
        """A cache under root as a clean close leaves it; its directory."""
        directory = root / "0123abcd"
        directory.mkdir(mode=0o700)
        for name in (*smoke_real.CACHE_FILES, "lock"):
            (directory / name).touch()
        return directory

    def test_a_closed_cache_holds_its_files_and_a_free_lock_alone(self):
        with TemporaryDirectory() as temporary:
            self.closed_cache(Path(temporary))
            smoke_real.require_closed_cache(Path(temporary))
        # A windowed model's cache (Inkling-2-Mini's, Flint's) keeps its KV
        # pages' window parts in a pair of their own.
        with TemporaryDirectory() as temporary:
            directory = self.closed_cache(Path(temporary))
            for name in smoke_real.WINDOW_FILES:
                (directory / name).touch()
            smoke_real.require_closed_cache(Path(temporary))
        for name, change in {
            "serving": lambda directory: (directory / "serving").touch(),
            "probation": lambda directory: (directory / "probation").touch(),
            "missing file": lambda directory: (directory / "state.slots").unlink(),
            "half a window pair": lambda directory: (
                directory / "kv-window.slots"
            ).touch(),
            "open to others": lambda directory: directory.chmod(0o755),
            "another namespace": lambda directory: (directory.parent / "fe").mkdir(),
            "no namespace": lambda directory: directory.rename(
                directory.with_name("N")
            ),
        }.items():
            with self.subTest(name=name), TemporaryDirectory() as temporary:
                change(self.closed_cache(Path(temporary)))
                with self.assertRaises(smoke_real.SmokeFailure):
                    smoke_real.require_closed_cache(Path(temporary))
        with TemporaryDirectory() as temporary:
            with (self.closed_cache(Path(temporary)) / "lock").open("rb") as held:
                smoke_real.fcntl.flock(held, smoke_real.fcntl.LOCK_EX)
                with self.assertRaisesRegex(smoke_real.SmokeFailure, "lock"):
                    smoke_real.require_closed_cache(Path(temporary))

    def run_persistent_cache(self, changes=(), switch=True, source="disk"):
        """Runs the scenario against scripted servers of a model whose
        reasoning a request's effort switches or not, each change (read,
        section, key, value) setting a key of one status read. Returns the
        bodies both turns sent, the directory each start was given and the
        closed-cache check."""
        statuses = [
            {
                "disk": {"persistent": True, "taken_back": {"states": 0}},
                "reasoning_switch": switch,
            },
            {"disk": {"write_behind": {"waiting": 1, "durable": 0}}},
            {
                "disk": {
                    "taken_back": {"states": 1, "kv_blocks": 186, "left_behind": 0}
                },
                "state": {"disk_hits": 0},
                "cache": {"kv_disk_hit_tokens": 0, "reused_tokens": 64},
            },
            {
                "state": {"disk_hits": 1},
                "cache": {"kv_disk_hit_tokens": 5952, "reused_tokens": 6016},
            },
        ]
        for read, section, key, value in changes:
            statuses[read][section][key] = value
        answers = [
            {
                "choices": [{"message": {"content": "Done"}}],
                "usage": {"prompt_tokens": 5980},
            },
            {
                "choices": [{"message": {"content": "Again"}}],
                "usage": {
                    "prompt_tokens_details": {
                        "state_source": source,
                        "lost_state": False,
                    }
                },
            },
        ]
        turns, starts = [], []
        server = mock.Mock(port=8000)

        def request(port, method, path, body, *, timeout):
            turns.append(json.loads(json.dumps(body)))
            return 200, answers[len(turns) - 1]

        @contextlib.contextmanager
        def serving(arguments, cache_dir):
            starts.append(cache_dir)
            yield server

        with (
            mock.patch.object(smoke_real, "serving", serving),
            mock.patch.object(smoke_real, "runtime_status", side_effect=statuses),
            mock.patch.object(smoke_real, "request", request),
            mock.patch.object(smoke_real, "require_closed_cache") as closed,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            smoke_real.run_persistent_cache(SimpleNamespace(model="test-model"))
        self.assertEqual(server.stop.call_count, 2)
        return turns, starts, closed

    def test_persistent_cache_scenario_restores_the_prompt_after_a_restart(self):
        turns, starts, closed = self.run_persistent_cache()
        self.assertEqual(starts, [starts[0]] * 2)
        self.assertEqual(closed.call_args_list, [mock.call(starts[0])] * 2)
        self.assertEqual([turn["max_completion_tokens"] for turn in turns], [32] * 2)
        # A model that reasons whatever a request asks has room to answer.
        turns, _, _ = self.run_persistent_cache(switch=False)
        self.assertEqual(
            [turn["max_completion_tokens"] for turn in turns],
            [32 + smoke_real.REASONING_ROOM] * 2,
        )
        first, second = (turn["messages"] for turn in turns)
        self.assertEqual(second[:1], first)
        self.assertEqual(
            second[1:],
            [
                {"role": "assistant", "content": "Done"},
                {"role": "user", "content": "Reply with one more short word."},
            ],
        )

    def test_persistent_cache_scenario_requires_what_a_restart_takes_back(self):
        for name, change in {
            "a tier that is not persistent": (0, "disk", "persistent", False),
            "a fresh cache that took back": (0, "disk", "taken_back", {"states": 1}),
            "no restore point to write": (
                1,
                "disk",
                "write_behind",
                {"waiting": 0, "durable": 0},
            ),
            "nothing taken back": (
                2,
                "disk",
                "taken_back",
                {"states": 0, "kv_blocks": 0, "left_behind": 0},
            ),
            "records left behind": (
                2,
                "disk",
                "taken_back",
                {"states": 1, "kv_blocks": 186, "left_behind": 1},
            ),
            "no state from disk": (3, "state", "disk_hits", 0),
            "too little from disk": (3, "cache", "kv_disk_hit_tokens", 4000),
            "too little reused": (3, "cache", "reused_tokens", 4064),
        }.items():
            with self.subTest(name=name), self.assertRaises(smoke_real.SmokeFailure):
                self.run_persistent_cache([change])
        # Usage that does not say the state came from the SSD cache.
        for source in ("memory", None):
            with (
                self.subTest(source=source),
                self.assertRaises(smoke_real.SmokeFailure),
            ):
                self.run_persistent_cache(source=source)

    @staticmethod
    def timeout_status(**changes):
        status = {
            "instance": "test-instance",
            "ready": True,
            "metal": {"healthy": True},
            "transport": {"restarts": 0, "pending": 0},
            "requests": {
                "submitted": 7,
                "completed": 5,
                "cancelled": 1,
                "timed_out": 1,
                "failed": 1,
            },
        }
        for key, value in changes.items():
            if isinstance(value, dict):
                status[key].update(value)
            else:
                status[key] = value
        return status

    def test_scoring_timeout_ends_timed_out_after_cleanup(self):
        # The engine counts a request its deadline ended, by its own deadline
        # or the frontend's cancel at it, in timed_out alone.
        before = self.timeout_status()
        active = self.timeout_status(
            requests={"submitted": 8}, transport={"pending": 1}
        )
        finishing = self.timeout_status(
            requests={"submitted": 8, "timed_out": 2}, transport={"pending": 1}
        )
        idle = self.timeout_status(requests={"submitted": 8, "timed_out": 2})
        with (
            mock.patch.object(
                smoke_real,
                "request",
                side_effect=[(200, status) for status in (active, finishing, idle)],
            ) as request,
            mock.patch.object(smoke_real.time, "sleep") as sleep,
        ):
            smoke_real.wait_for_timeout_cleanup(8000, before)
        self.assertEqual(request.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_scoring_timeout_rejects_invalid_outcomes_and_unhealthy_runtime(self):
        cases = {
            "not_admitted": {"requests": {"submitted": 7}},
            "extra_request": {"requests": {"submitted": 9}},
            "completed": {"requests": {"completed": 6}},
            "failed": {"requests": {"failed": 2}},
            "cancelled": {"requests": {"cancelled": 2}},
            "double_timeout": {"requests": {"timed_out": 3}},
            "new_instance": {"instance": "replacement"},
            "native_restart": {"transport": {"restarts": 1}},
            "not_ready": {"ready": False},
            "metal_unhealthy": {"metal": {"healthy": False}},
        }
        for name, changes in cases.items():
            with self.subTest(name=name):
                after = self.timeout_status(requests={"submitted": 8, "timed_out": 2})
                for key, value in changes.items():
                    if isinstance(value, dict):
                        after[key].update(value)
                    else:
                        after[key] = value
                with (
                    mock.patch.object(smoke_real, "request", return_value=(200, after)),
                    self.assertRaises(smoke_real.SmokeFailure),
                ):
                    smoke_real.wait_for_timeout_cleanup(8000, self.timeout_status())

    def test_scoring_timeout_cleanup_has_a_deadline(self):
        for timed_out, pending in ((1, 0), (1, 1), (2, 1)):
            with self.subTest(terminal=timed_out == 2, pending=pending):
                stuck = self.timeout_status(
                    requests={"submitted": 8, "timed_out": timed_out},
                    transport={"pending": pending},
                )
                with (
                    mock.patch.object(smoke_real, "request", return_value=(200, stuck)),
                    mock.patch.object(
                        smoke_real.time, "monotonic", side_effect=[0, 120]
                    ),
                    self.assertRaisesRegex(
                        smoke_real.SmokeFailure, "cleanup did not finish"
                    ),
                ):
                    smoke_real.wait_for_timeout_cleanup(8000, self.timeout_status())

    @staticmethod
    def assistant_message(text):
        return {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        }

    def run_images(self, output, reused=None, switch=True):
        """run_images over canned answers: the red image encoded once, its
        repeat a prefix hit and, behind another system prompt, its cached rows
        reused, or the image telemetry `reused` after that request. Returns
        each request's output limit, for a model whose effort switches its
        reasoning off or not (`switch`)."""
        red = {"choices": [{"message": {"content": "red"}}]}
        repeat = {
            **red,
            "metrics": {"cache": {"status": "hit", "matched_tokens": 24}},
        }
        blue = {
            "choices": [{"message": {"content": "blue"}}],
            "metrics": {"cache": {"matched_tokens": 0}},
        }
        encoded = {"encodes": 1, "embedding_reuses": 0, "embedding_evictions": 0}
        documents = [
            {"images": {**encoded, "encodes": 0}},
            red,
            {"images": encoded},
            repeat,
            {"images": encoded},
            red,
            {"images": reused or {**encoded, "embedding_reuses": 1}},
            blue,
            {"type": "message", "content": [{"type": "text", "text": "red"}]},
            {"object": "response", "output": output},
        ]
        with (
            mock.patch.object(
                smoke_real, "request", side_effect=[(200, item) for item in documents]
            ) as request,
            mock.patch.object(
                smoke_real, "image_data_url", return_value="data:image/png;base64,AA=="
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            smoke_real.run_images(8000, "test-model", "test-request", switch)
        limits = ("max_completion_tokens", "max_tokens", "max_output_tokens")
        return [
            body[key]
            for call in request.call_args_list
            for body in call.args[3:]
            for key in limits
            if key in body
        ]

    def test_image_requests_leave_room_for_reasoning_the_model_does_anyway(self):
        for switch in (True, False):
            with self.subTest(switch=switch):
                limits = self.run_images(
                    [self.assistant_message("Blue.")], switch=switch
                )
                room = 0 if switch else smoke_real.REASONING_ROOM
                self.assertEqual(limits, [32 + room] * 5 + [1024 + room])

    def test_image_rows_the_cache_let_go_are_encoded_again(self):
        self.run_images(
            [self.assistant_message("Blue.")],
            reused={"encodes": 2, "embedding_reuses": 0, "embedding_evictions": 1},
        )

    def test_image_rows_the_cache_kept_are_reused(self):
        cases = {
            "encoded again": (2, 0, 0),
            "neither": (1, 0, 0),
            "evicted, then neither": (1, 0, 1),
            "evicted, then both": (2, 1, 1),
        }
        for name, (encodes, reuses, evictions) in cases.items():
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    smoke_real.SmokeFailure, "re-ran the vision tower"
                ),
            ):
                self.run_images(
                    [self.assistant_message("Blue.")],
                    reused={
                        "encodes": encodes,
                        "embedding_reuses": reuses,
                        "embedding_evictions": evictions,
                    },
                )

    def test_responses_image_accepts_final_assistant_text(self):
        self.run_images(
            [
                {"type": "reasoning", "summary": [{"text": "It may be red."}]},
                self.assistant_message("Blue."),
            ]
        )

    def test_responses_image_rejects_blue_outside_final_assistant_text(self):
        blue_message = self.assistant_message("blue")
        red_message = self.assistant_message("red")
        reasoning = {"type": "reasoning", "summary": [{"text": "Maybe blue."}]}
        cases = {
            "reasoning": [reasoning, red_message],
            "earlier_assistant": [blue_message, red_message],
            "no_assistant": [reasoning],
            "different_role": [red_message, {**blue_message, "role": "user"}],
            "other_content": [
                {
                    **red_message,
                    "content": [
                        {"type": "reasoning_text", "text": "blue"},
                        {"type": "output_text", "text": "red"},
                    ],
                }
            ],
        }
        for name, output in cases.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    smoke_real.SmokeFailure, "Responses image answer"
                ):
                    self.run_images(output)

    def test_requests_send_the_api_key_the_server_requires(self):
        for key in (None, "", "secret"):
            with self.subTest(key=key):
                environment = {} if key is None else {"SPLASH_API_KEY": key}
                with (
                    mock.patch.dict(smoke_real.os.environ, environment, clear=True),
                    mock.patch.object(
                        smoke_real.http.client, "HTTPConnection"
                    ) as connection,
                ):
                    response = connection.return_value.getresponse.return_value
                    response.status = 200
                    response.read.return_value = b"{}"
                    smoke_real.request(8000, "GET", "/status")
                    smoke_real.request(8000, "POST", "/v1/models", {"a": 1})
                    smoke_real.stream_request(8000, "/v1/chat/completions", {})
                calls = connection.return_value.request.call_args_list
                headers = [call.args[3] for call in calls]
                self.assertEqual(
                    [header.get("Authorization") for header in headers],
                    [f"Bearer {key}" if key else None] * 3,
                )
                self.assertNotIn("Content-Type", headers[0])
                self.assertEqual(headers[1]["Content-Type"], "application/json")

    def test_discovery_reads_the_served_model_modalities(self):
        for modalities in (VISION, ["text"]):
            with self.subTest(modalities=modalities):
                server = FakeServer(modalities)
                with mock.patch.object(smoke_real, "request", server):
                    self.assertEqual(
                        smoke_real.input_modalities(8000, "test-model"), modalities
                    )
        cases = {
            "unlisted model": ("other-model", {}),
            "no modalities": ("test-model", {"input_modalities": None}),
            "vision disagrees": ("test-model", {"vision": True}),
        }
        for name, (model, status) in cases.items():
            with self.subTest(name=name):
                server = FakeServer(["text"] if name == "vision disagrees" else VISION)
                if name == "no modalities":
                    server.modalities = None
                original = server.status
                server.status = lambda original=original, status=status: {
                    **original(),
                    **status,
                }
                with (
                    mock.patch.object(smoke_real, "request", server),
                    self.assertRaises(smoke_real.SmokeFailure),
                ):
                    smoke_real.input_modalities(8000, model)

    def test_run_branches_on_modalities_and_the_template_probe(self):
        stream = (
            200,
            "text/event-stream",
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
            b'data: {"choices":[],"usage":{"completion_tokens":1}}\n'
            b"data: [DONE]\n",
        )

        def chat(body):
            if body.get("tools"):
                arguments = json.dumps({"value": "ok"})
                call = {"function": {"name": "record_probe", "arguments": arguments}}
                return {"choices": [{"message": {"tool_calls": [call]}}]}
            if body.get("response_format"):
                return {"choices": [{"message": {"content": '{"result": "ok"}'}}]}
            return {
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 5},
            }

        for modalities, later_system in (
            (VISION, "native"),
            (["text"], "patched"),
            (["text"], "unsupported"),
        ):
            with self.subTest(modalities=modalities, later_system=later_system):
                server = FakeServer(modalities, later_system)

                def answer(port, method, path, body=None, **_kwargs):
                    if path == "/v1/chat/completions":
                        return 200, chat(body)
                    if path == "/v1/responses":
                        return 200, {"object": "response"}
                    if path == "/v1/messages":
                        if later_system == "unsupported":
                            message = chat_templates.LATER_SYSTEM_UNSUPPORTED
                            return 400, {"type": "error", "error": {"message": message}}
                        return 200, {"type": "message", "content": [{"text": "PONG"}]}
                    return server(port, method, path, body)

                with (
                    mock.patch.object(smoke_real, "request", answer),
                    mock.patch.object(
                        smoke_real, "stream_request", return_value=stream
                    ),
                    mock.patch.object(smoke_real, "run_images") as images,
                    mock.patch.object(smoke_real, "run_text_only") as text_only,
                    mock.patch.object(
                        smoke_real, "run_protocol_extensions"
                    ) as extensions,
                    mock.patch.object(smoke_real, "run_judgments"),
                    mock.patch.object(smoke_real, "run_sampling") as sampling,
                    mock.patch.object(
                        smoke_real, "run_thinking_budget_under_grammar"
                    ) as thinking_budget,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    smoke_real.run(8000, "test-model")
                vision = "image" in modalities
                self.assertTrue(sampling.called)
                self.assertTrue(thinking_budget.called)
                self.assertEqual(images.called, vision)
                self.assertEqual(text_only.called, not vision)
                self.assertEqual(extensions.call_args.args[2], vision)
                self.assertEqual(
                    any(path == "/apply-template" for _, path, _ in server.calls),
                    later_system != "unsupported",
                )

    def test_a_model_that_reasons_by_itself_has_room_to_answer(self):
        # Where a request's effort leaves the model reasoning, each request
        # whose answer is checked has room for its reasoning, the JSON asked
        # for is named, the inline instruction may show in the reasoning and
        # no thinking budget is checked, as such a model may not reason;
        # where the effort turns reasoning off, the requests and checks are
        # the ones a model without reasoning takes.
        stream = (
            200,
            "text/event-stream",
            b'data: {"choices":[{"delta":{"content":"hi"}}]}\n'
            b'data: {"choices":[],"usage":{"completion_tokens":1}}\n'
            b"data: [DONE]\n",
        )
        answered = [{"type": "text", "text": "PONG"}]
        weighed = [
            {"type": "thinking", "thinking": "Reply with only PONG?", "signature": "s"},
            {"type": "text", "text": "Ready."},
        ]
        for switch, blocks, passes in (
            (True, answered, True),
            (True, weighed, False),
            (False, answered, True),
            (False, weighed, True),
        ):
            with self.subTest(switch=switch, blocks=blocks):
                server = FakeServer(["text"], reasoning_switch=switch)
                limits, prompts = {}, {}

                def answer(
                    port, method, path, body=None, server=server, blocks=blocks, **_
                ):
                    if body and body.get("tools"):
                        limits["tool"] = body["max_completion_tokens"]
                        arguments = json.dumps({"value": "ok"})
                        call = {
                            "function": {"name": "record_probe", "arguments": arguments}
                        }
                        return 200, {"choices": [{"message": {"tool_calls": [call]}}]}
                    if body and body.get("response_format"):
                        limits["json"] = body["max_completion_tokens"]
                        prompts["json"] = body["messages"][0]["content"]
                        content = '{"result": "ok"}'
                        return 200, {"choices": [{"message": {"content": content}}]}
                    if path == "/v1/responses":
                        return 200, {"object": "response"}
                    if path == "/v1/messages":
                        limits["messages"] = body["max_tokens"]
                        return 200, {"type": "message", "content": blocks}
                    return server(port, method, path, body)

                def stream_request(port, path, body):
                    limits["stream"] = body["max_completion_tokens"]
                    return stream

                with (
                    mock.patch.object(smoke_real, "request", answer),
                    mock.patch.object(smoke_real, "stream_request", stream_request),
                    mock.patch.object(smoke_real, "run_text_only"),
                    mock.patch.object(
                        smoke_real, "run_protocol_extensions"
                    ) as extensions,
                    mock.patch.object(smoke_real, "run_judgments"),
                    mock.patch.object(smoke_real, "run_sampling") as sampling,
                    mock.patch.object(
                        smoke_real, "run_thinking_budget_under_grammar"
                    ) as thinking_budget,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    if not passes:
                        with self.assertRaisesRegex(
                            smoke_real.SmokeFailure, "instruction was not followed"
                        ):
                            smoke_real.run(8000, "test-model")
                        continue
                    smoke_real.run(8000, "test-model")
                room = 0 if switch else smoke_real.REASONING_ROOM
                self.assertEqual(
                    limits,
                    {
                        "stream": 32 + room,
                        "tool": 96 + room,
                        "json": 64 + room,
                        "messages": 32 + room,
                    },
                )
                self.assertEqual(
                    prompts["json"].startswith("Return the required JSON for request"),
                    switch,
                )
                if not switch:
                    self.assertTrue(
                        prompts["json"].startswith('Return {"result": "ok"}')
                    )
                self.assertEqual(thinking_budget.called, switch)
                self.assertEqual(sampling.call_args.args[2], switch)
                self.assertEqual(extensions.call_args.args[3], switch)

    def test_hidden_thinking_may_be_absent_only_where_the_model_decides(self):
        def serve(blocks, limits):
            def answer(port, method, path, body=None, **_kwargs):
                if path.startswith("/v1/messages/count_tokens"):
                    return 200, {"input_tokens": 9}
                if path == "/v1/responses":
                    return 200, {"object": "response"}
                if body.get("tools"):
                    limits["call"] = body["max_tokens"]
                    call = {"function": {"name": "lookup", "arguments": "{}"}}
                    return 200, {"choices": [{"message": {"tool_calls": [call]}}]}
                if path == "/v1/chat/completions":
                    return 200, {"choices": [{"message": {"content": "4"}}]}
                if body["thinking"]["type"] == "adaptive":
                    return 200, {"content": blocks}
                if "format" in body.get("output_config", {}):
                    limits["json"] = body["max_tokens"]
                    text = '{"answer": "yes"}'
                    return 200, {"content": [{"type": "text", "text": text}]}
                if "context_management" in body:
                    limits["continuation"] = body["max_tokens"]
                return 200, {
                    "content": [{"type": "text", "text": "4"}],
                    "usage": {"input_tokens": 9},
                }

            return answer

        hidden = {"type": "thinking", "thinking": "", "signature": "s"}
        leaked = {"type": "thinking", "thinking": "Four.", "signature": "s"}
        for blocks, switch, passes in (
            ([hidden], True, True),
            ([], True, False),
            ([leaked], True, False),
            ([hidden], False, True),
            ([], False, True),
            ([leaked], False, False),
        ):
            with self.subTest(blocks=blocks, switch=switch):
                limits = {}
                with (
                    mock.patch.object(smoke_real, "request", serve(blocks, limits)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    if passes:
                        smoke_real.run_protocol_extensions(
                            8000, "test-model", False, switch
                        )
                    else:
                        with self.assertRaisesRegex(
                            smoke_real.SmokeFailure, "hidden thinking"
                        ):
                            smoke_real.run_protocol_extensions(
                                8000, "test-model", False, switch
                            )
                if passes:
                    room = 0 if switch else smoke_real.REASONING_ROOM
                    self.assertEqual(
                        limits,
                        {
                            "json": 64 + room,
                            "call": 64 + room,
                            "continuation": 32 + room,
                        },
                    )

    def test_sampling_requires_repeats_the_tool_call_and_the_whole_budget(self):
        def serve(
            repeat=True,
            arguments=None,
            ignored=32,
            heaviest="x",
            failing=None,
            verify_rows="all",
        ):
            answers = iter(("first", "second", "second" if repeat else "third"))

            def answer(port, method, path, body=None, **_kwargs):
                if path == "/status":
                    return 200, {"verify_rows": verify_rows}
                if body.get("min_p") == 0.1 and failing == "min_p":
                    raise TimeoutError("timed out")
                if body.get("tools"):
                    call = {
                        "function": {
                            "name": "record_probe",
                            "arguments": json.dumps(arguments or {"value": "ok"}),
                        }
                    }
                    return 200, {"choices": [{"message": {"tool_calls": [call]}}]}
                usage = {"completion_tokens": ignored if body.get("ignore_eos") else 5}
                if body.get("min_p") == 1:
                    content = heaviest
                elif body.get("temperature"):
                    content = "mon, tue"
                else:
                    content = next(answers, "x")
                return 200, {
                    "choices": [{"message": {"content": content}}],
                    "usage": usage,
                }

            return answer

        with (
            mock.patch.object(smoke_real, "request", serve()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            smoke_real.run_sampling(8000, "test-model")
        # Where the measured costs choose the rows, greedy answers need not
        # repeat.
        output = io.StringIO()
        with (
            mock.patch.object(
                smoke_real,
                "request",
                serve(repeat=False, heaviest="y", verify_rows="auto"),
            ),
            contextlib.redirect_stdout(output),
        ):
            smoke_real.run_sampling(8000, "test-model")
        self.assertIn("greedy answers not compared", output.getvalue())
        for failure, server in (
            ("did not repeat", serve(repeat=False)),
            ("min_p 1 did not answer", serve(heaviest="y")),
            ("tool call failed", serve(arguments={"value": "no"})),
            ("stopped early", serve(ignored=7)),
            ("concurrent min_p request failed", serve(failing="min_p")),
        ):
            with (
                self.subTest(failure=failure),
                mock.patch.object(smoke_real, "request", server),
                self.assertRaisesRegex(smoke_real.SmokeFailure, failure),
            ):
                smoke_real.run_sampling(8000, "test-model")

    def test_thinking_budget_under_grammar_needs_every_answer_and_a_wait(self):
        schema = {"type": "object"}

        def serve(
            failing=None,
            past=(5, 6),
            content='{"result": "ok"}',
            reasoning="饕餮",
            finish="stop",
            bodies=None,
            end=1,
        ):
            def answer(port, method, path, body=None, **_kwargs):
                if bodies is not None:
                    bodies.append(body)
                budget = body["thinking_token_budget"]
                if budget == failing:
                    return 400, {"error": {"code": "constraint_error"}}
                message = {"content": content, "reasoning_content": reasoning}
                # Every cut adds the end's text before </think>, Qwen's line
                # break unless `end` says otherwise.
                usage = {"reasoning_tokens": budget + end + (budget in past)}
                return 200, {
                    "choices": [{"message": message, "finish_reason": finish}],
                    "usage": {"completion_tokens_details": usage},
                }

            return answer

        bodies = []
        for server in (
            serve(bodies=bodies),
            # An answer the output limit cuts short is not checked.
            serve(content='{"result"', finish="length"),
            # Reasoning that reached no split character needs no wait.
            serve(past=(), reasoning="Here is a thinking process"),
        ):
            with (
                mock.patch.object(smoke_real, "request", server),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                smoke_real.run_thinking_budget_under_grammar(8000, "test-model", schema)
        self.assertEqual(
            [body["thinking_token_budget"] for body in bodies], list(range(49))
        )
        for body in bodies:
            self.assertNotEqual(body["reasoning_effort"], "none")
            self.assertEqual(body["response_format"]["json_schema"]["schema"], schema)
        for failure, server in (
            ("thinking budget 9 under a grammar failed", serve(failing=9)),
            ("broke its output", serve(content='{"result": "no"}')),
            ("broke its output", serve(reasoning="\ufffd")),
            ("holds a split character, yet no thinking budget", serve(past=())),
            ("holds a split character, yet no thinking budget", serve(past=(), end=3)),
        ):
            with (
                self.subTest(failure=failure),
                mock.patch.object(smoke_real, "request", server),
                self.assertRaisesRegex(smoke_real.SmokeFailure, failure),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                smoke_real.run_thinking_budget_under_grammar(8000, "test-model", schema)

    def test_text_only_refuses_every_media_request_and_serves_text(self):
        def run(server):
            with (
                mock.patch.object(smoke_real, "request", server),
                mock.patch.object(
                    smoke_real,
                    "image_data_url",
                    return_value="data:image/png;base64,AA==",
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                smoke_real.run_text_only(8000, "test-model", "nonce")

        server = FakeServer(["text"])
        run(server)
        sent = [(path, media(body)) for method, path, body in server.calls if body]
        self.assertEqual(
            sent,
            [
                ("/v1/chat/completions", "image"),
                ("/v1/chat/completions", "PDF"),
                ("/v1/messages", "image"),
                ("/v1/messages", "PDF"),
                ("/v1/responses", "image"),
                ("/v1/chat/completions", None),
            ],
        )

        served = FakeServer(["text"])
        served.refuse = False
        with self.assertRaisesRegex(smoke_real.SmokeFailure, "not refused"):
            run(served)

        for name, document in {
            "other message": {"error": {"message": "image input is not supported"}},
            "other modality": refusal("PDF"),
            "no error": {},
        }.items():
            with self.subTest(name=name):
                server = FakeServer(["text"])
                original = server.__call__

                def answer(port, method, path, body=None, document=document, **_):
                    if (
                        body
                        and media(body) == "image"
                        and path == "/v1/chat/completions"
                    ):
                        return 400, document
                    return original(port, method, path, body)

                with self.assertRaisesRegex(smoke_real.SmokeFailure, "not refused"):
                    run(answer)

        for name, change in {
            "text fails": lambda server, path, body: (
                (500, {"error": {}}) if body and not media(body) else None
            ),
            "media reached the runtime": lambda server, path, body: (
                server.requests.update(submitted=server.requests["submitted"] + 1)
                if body and media(body)
                else None
            ),
            "media failed in the runtime": lambda server, path, body: (
                server.requests.update(failed=server.requests["failed"] + 1)
                if body and media(body)
                else None
            ),
        }.items():
            with self.subTest(name=name):
                server = FakeServer(["text"])
                original = server.__call__

                def answer(
                    port, method, path, body=None, change=change, server=server, **_
                ):
                    return change(server, path, body) or original(
                        port, method, path, body
                    )

                with self.assertRaises(smoke_real.SmokeFailure):
                    run(answer)

    def test_refusal_matches_the_server_messages(self):
        for modality in ("image", "PDF"):
            for anthropic in (False, True):
                document = refusal(modality, anthropic)
                self.assertTrue(
                    smoke_real.language_only_refusal(400, document, modality)
                )
                self.assertFalse(
                    smoke_real.language_only_refusal(200, document, modality)
                )
        self.assertIn(smoke_real.VISION_UNAVAILABLE, chat_messages.VISION_UNAVAILABLE)
        self.assertIn(
            smoke_real.LATER_SYSTEM_UNSUPPORTED, chat_templates.LATER_SYSTEM_UNSUPPORTED
        )
        self.assertEqual(
            set(smoke_real.LATER_SYSTEM_IN_PLACE) | {"unsupported"},
            {chat_templates.NATIVE, chat_templates.PATCHED, chat_templates.UNSUPPORTED},
        )

    def test_chat_template_probe_and_in_place_rendering(self):
        def run(server):
            with (
                mock.patch.object(smoke_real, "request", server),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                return smoke_real.run_chat_template(8000, "test-model")

        for later_system in (
            "native",
            "patched",
            {"default": "patched", "tool_use": "native"},
        ):
            with self.subTest(later_system=later_system):
                server = FakeServer(later_system=later_system)
                self.assertIn(run(server), ("native", "patched"))
                rendered = [
                    body for _, path, body in server.calls if path == "/apply-template"
                ]
                self.assertEqual(len(rendered), 1)
                roles = [message["role"] for message in rendered[0]["messages"]]
                self.assertEqual(
                    roles, ["system", "user", "assistant", "system", "user"]
                )
        # A template that does not render later system messages is not asked.
        server = FakeServer(
            later_system={"default": "unsupported", "tool_use": "native"}
        )
        self.assertEqual(run(server), "unsupported")
        self.assertFalse(any(path == "/apply-template" for _, path, _ in server.calls))

        later = "<|im_start|>system\nFrom now on answer in French.<|im_end|>\n"
        misplaced = IN_PLACE.replace(later, "")
        misplaced = misplaced.replace(
            "<|im_start|>system\nYou are a terse assistant.<|im_end|>\n",
            "<|im_start|>system\nYou are a terse assistant.\n\n"
            "From now on answer in French.<|im_end|>\n",
        )
        inline = IN_PLACE.replace(
            later, "<|im_start|>user\nFrom now on answer in French.<|im_end|>\n"
        )
        for name, (later_system, prompt) in {
            "dropped": ("native", IN_PLACE.replace(later, "")),
            "rendered twice": ("native", IN_PLACE.replace(later, later + later)),
            "moved to the front": ("patched", misplaced),
            "rendered as a user turn": ("patched", inline),
            "no probe": (None, IN_PLACE),
            "unknown probe result": ("renders", IN_PLACE),
            "named without default": ({"tool_use": "native"}, IN_PLACE),
        }.items():
            with self.subTest(name=name), self.assertRaises(smoke_real.SmokeFailure):
                run(FakeServer(later_system=later_system, prompt=prompt))


if __name__ == "__main__":
    unittest.main()
