"""Standard model IDs select native adapters across HTTP APIs."""

import json
import tempfile
import threading
from pathlib import Path
from unittest import mock
from urllib.parse import quote

from dev.tests.server_fixtures import (
    FakeRuntime,
    HarnessTestCase,
    Plan,
    anthropic_body,
    chat_body,
    responses_body,
    stream_events,
)
from server.protocol import AdapterCommandKind as Command


class NativeRegistry:
    """Deterministic native control plane with versioned, immutable leases."""

    def __init__(self):
        self.lock = threading.Lock()
        self.current = {}
        self.leases = {}
        self.pins = []
        self.commands = []
        self.serial = 0

    def command(self, operation, name="", path="", *, lease=0, **kwargs):
        with self.lock:
            self.commands.append((operation, name))
            if operation == Command.LIST:
                return {
                    "adapters": [
                        {"name": name, "version": version}
                        for name, version in self.current.items()
                    ]
                }
            if operation == Command.REGISTER:
                self.serial += 1
                version = f"version-{self.serial}"
                self.current[name] = version
                return {"name": name, "version": version}
            if operation == Command.UNLOAD:
                if name not in self.current:
                    return {"error": f"unknown adapter: {name}"}
                del self.current[name]
                return {"name": name}
            if operation == Command.PIN:
                if name not in self.current:
                    return {"error": f"unknown adapter: {name}"}
                version = self.current[name]
                self.leases[lease] = (name, version)
                self.pins.append((name, version, lease))
                return {"version": version}
            if operation == Command.RELEASE:
                del self.leases[lease]
                return {}
            raise AssertionError(operation)


class ModelAdapterIdsTests(HarnessTestCase):
    def setUp(self):
        super().setUp()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "adapter").mkdir()
        self.runtime = FakeRuntime()
        self.harness_ = self.harness(self.runtime, served_model_names=("served-alias",))
        self.harness_.server.lora_root = self.root.resolve()
        self.registry = NativeRegistry()
        patcher = mock.patch.object(
            self.harness_.backend, "adapter_command", side_effect=self.registry.command
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def register(self, name):
        status, _, payload = self.harness_.request(
            "POST", "/v1/adapters", {"name": name, "path": "adapter"}
        )
        self.assertEqual(status, 200, payload)
        return json.loads(payload)["version"]

    def unload(self, name):
        status, _, payload = self.harness_.request(
            "POST", "/v1/adapters/unload", {"name": name}
        )
        self.assertEqual(status, 200, payload)

    def assert_models(self, payload, stream, expected):
        rows = stream_events(payload) if stream else [json.loads(payload)]
        models = [
            item["model"]
            for row in rows
            for item in (row, row.get("response", {}), row.get("message", {}))
            if "model" in item
        ]
        self.assertTrue(models, payload)
        self.assertEqual(set(models), {expected})

    def test_discovery_tracks_native_registry_and_unload(self):
        name = "team/adapter"
        self.register(name)
        status, _, payload = self.harness_.request("GET", "/v1/models")
        self.assertEqual(status, 200, payload)
        catalog = json.loads(payload)
        self.assertIn(name, [model["id"] for model in catalog["data"]])
        path = "/v1/models/" + quote(name, safe="")
        status, _, payload = self.harness_.request("GET", path)
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["id"], name)
        self.unload(name)
        self.assertEqual(self.harness_.request("GET", path)[0], 404)
        status, _, payload = self.harness_.request("GET", "/v1/models")
        self.assertEqual(status, 200, payload)
        self.assertNotIn(name, [model["id"] for model in json.loads(payload)["data"]])

    def test_discovery_reads_fresh_native_state(self):
        self.registry.current["externally-loaded"] = "native-version"
        status, _, payload = self.harness_.request("GET", "/v1/models")
        self.assertEqual(status, 200, payload)
        self.assertIn(
            "externally-loaded", [model["id"] for model in json.loads(payload)["data"]]
        )
        status, _, payload = self.harness_.request_and_wait(
            "POST", "/v1/chat/completions", chat_body(model="externally-loaded")
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            self.registry.pins[-1][:2], ("externally-loaded", "native-version")
        )
        del self.registry.current["externally-loaded"]
        self.assertEqual(
            self.harness_.request("GET", "/v1/models/externally-loaded")[0], 404
        )
        before = len(self.runtime.requests)
        status, _, _ = self.harness_.request(
            "POST", "/v1/chat/completions", chat_body(model="externally-loaded")
        )
        self.assertEqual(status, 404)
        self.assertEqual(len(self.runtime.requests), before)

    def test_model_discovery_is_not_cached(self):
        self.register("owner/model")
        for path, expected in (
            ("/v1/models", 200),
            ("/v1/models/test-model", 200),
            ("/v1/models/owner/model", 200),
            ("/v1/models/missing", 404),
        ):
            with self.subTest(path=path):
                connection = self.harness_.connection()
                try:
                    connection.request("GET", path)
                    response = connection.getresponse()
                    response.read()
                    self.assertEqual(response.status, expected)
                    self.assertIn("no-store", response.getheader("Cache-Control", ""))
                finally:
                    connection.close()

    def test_registration_only_accepts_names_retrievable_without_url_escaping(self):
        for name in (
            "coding#v2",
            "coding?version=2",
            "coding%2Fv2",
            "coding v2",
            "/coding",
            "coding/",
            "owner//model",
            "owner/../model",
            "owner/./model",
        ):
            with self.subTest(name=name):
                before = len(self.registry.commands)
                status, _, _ = self.harness_.request(
                    "POST", "/v1/adapters", {"name": name, "path": "adapter"}
                )
                self.assertEqual(status, 400)
                self.assertNotIn(
                    Command.REGISTER,
                    [operation for operation, _ in self.registry.commands[before:]],
                )
        self.register("owner/model")
        status, _, payload = self.harness_.request("GET", "/v1/models/owner/model")
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["id"], "owner/model")

    def test_tokenize_does_not_ignore_explicit_adapter_for_nonstring_model(self):
        status, _, payload = self.harness_.request(
            "POST",
            "/tokenize",
            {"model": 7, "lora_adapter": "missing", "content": "hello"},
        )
        self.assertEqual(status, 400, payload)
        self.assertIn(
            "unknown adapter: missing", json.loads(payload)["error"]["message"]
        )

    def test_nonstring_model_keeps_dialect_validation(self):
        for enabled in (False, True):
            harness = self.harness_ if enabled else self.harness()
            for value in ([], {}, 42, True):
                for path, body, expected in (
                    ("/v1/messages", anthropic_body(model=value), 400),
                    (
                        "/v1/systemone",
                        {
                            "model": value,
                            "state": {},
                            "questions": {"q": {"type": "noul"}},
                        },
                        422,
                    ),
                ):
                    with self.subTest(enabled=enabled, value=value, path=path):
                        status, _, payload = harness.request("POST", path, body)
                        self.assertEqual(status, expected, payload)

    def test_served_names_cannot_be_registered_as_adapters(self):
        for name in ("test-model", "served-alias"):
            with self.subTest(name=name):
                before = len(self.registry.commands)
                status, _, _ = self.harness_.request(
                    "POST", "/v1/adapters", {"name": name, "path": "adapter"}
                )
                self.assertEqual(status, 400)
                self.assertNotIn(
                    Command.REGISTER,
                    [operation for operation, _ in self.registry.commands[before:]],
                )

    def test_generation_selects_and_echoes_without_cross_request_leakage(self):
        version = self.register("special")
        cases = (
            ("/v1/chat/completions", lambda **kw: chat_body(**kw)),
            (
                "/v1/completions",
                lambda **kw: {"prompt": "hello", "max_tokens": 4, **kw},
            ),
            ("/v1/responses", lambda **kw: responses_body(store=False, **kw)),
            ("/v1/messages", lambda **kw: anthropic_body(**kw)),
        )
        for path, body in cases:
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    status, _, payload = self.harness_.request_and_wait(
                        "POST", path, body(model="special", stream=stream)
                    )
                    self.assertEqual(status, 200, payload)
                    self.assert_models(payload, stream, "special")
                    name, pinned_version, lease = self.registry.pins[-1]
                    self.assertEqual((name, pinned_version), ("special", version))
                    self.assertEqual(
                        self.runtime.requests[-1].frame.adapter_lease, lease
                    )
                    self.assertNotIn(lease, self.registry.leases)
                    count = len(self.registry.pins)
                    status, _, payload = self.harness_.request_and_wait(
                        "POST", path, body(model="test-model", stream=stream)
                    )
                    self.assertEqual(status, 200, payload)
                    self.assert_models(payload, stream, "test-model")
                    self.assertEqual(len(self.registry.pins), count)
                    self.assertEqual(self.runtime.requests[-1].frame.adapter_lease, 0)

    def test_responses_followup_uses_its_own_model(self):
        first = self.register("first")
        second = self.register("second")
        status, _, payload = self.harness_.request_and_wait(
            "POST", "/v1/responses", responses_body(model="first")
        )
        self.assertEqual(status, 200, payload)
        self.assert_models(payload, False, "first")
        response_id = json.loads(payload)["id"]
        status, _, payload = self.harness_.request_and_wait(
            "POST",
            "/v1/responses",
            responses_body(model="second", previous_response_id=response_id),
        )
        self.assertEqual(status, 200, payload)
        self.assert_models(payload, False, "second")
        self.assertEqual(
            [pin[:2] for pin in self.registry.pins],
            [("first", first), ("second", second)],
        )
        self.assertEqual(
            [request.frame.adapter_lease for request in self.runtime.requests],
            [pin[2] for pin in self.registry.pins],
        )

    def test_conflicting_selectors_are_rejected(self):
        self.register("first")
        self.register("second")
        for fields in (
            {"model": "first", "lora_adapter": "second"},
            {"model": "first", "lora_adapter": "base"},
        ):
            with self.subTest(fields=fields):
                before = len(self.runtime.requests)
                status, _, _ = self.harness_.request(
                    "POST", "/v1/chat/completions", chat_body(**fields)
                )
                self.assertEqual(status, 400)
                self.assertEqual(len(self.runtime.requests), before)

    def test_stream_keeps_lease_through_replace_and_unload(self):
        old = self.register("special")
        blocked = Plan([[4]], block=True)
        self.runtime.plans.append(blocked)
        connection, response = self.harness_.open_stream(
            "/v1/chat/completions", chat_body(model="special", stream=True)
        )
        self.addCleanup(connection.close)
        self.addCleanup(response.close)
        self.addCleanup(blocked.release.set)
        self.assertEqual(response.status, 200)
        self.assertTrue(blocked.started.wait(2))
        name, version, lease = self.registry.pins[-1]
        self.assertEqual((name, version), ("special", old))
        self.assertEqual(self.runtime.requests[-1].frame.adapter_lease, lease)
        new = self.register("special")
        self.assertNotEqual(new, old)
        self.assertEqual(self.registry.leases[lease], ("special", old))
        status, _, payload = self.harness_.request(
            "POST", "/v1/responses", responses_body(model="special", store=False)
        )
        self.assertEqual(status, 200, payload)
        self.assert_models(payload, False, "special")
        self.assertEqual(self.registry.pins[-1][:2], ("special", new))
        self.unload("special")
        self.assertEqual(self.registry.leases[lease], ("special", old))
        before = len(self.runtime.requests)
        status, _, _ = self.harness_.request(
            "POST", "/v1/chat/completions", chat_body(model="special")
        )
        self.assertEqual(status, 404)
        self.assertEqual(len(self.runtime.requests), before)
        blocked.release.set()
        payload = response.read()
        self.assert_models(payload, True, "special")
        self.assertTrue(self.harness_.server.connections.idle.wait(2))
        self.assertNotIn(lease, self.registry.leases)
