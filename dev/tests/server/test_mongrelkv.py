"""Tests for Splash's opt-in MongrelKV server policy, dialects, and canonical SDK integration."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from install import launcher
from server import mongrelkv, request_fields, serve_options
from server.dialects import anthropic, responses
from server.errors import APIError

ROOT = Path(__file__).resolve().parents[3]


def _conformance_dir() -> Path:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env:
        return Path(env)
    return ROOT.parent / "mongrelkv" / "conformance"


def _parse_serve_only(argv: list[str]):
    import argparse

    parser = argparse.ArgumentParser()
    serve_options.add_serve_arguments(parser)
    args = parser.parse_args(argv)
    serve_options.check_serve_arguments(parser, args)
    return args


class MongrelKvServeOptionsTests(unittest.TestCase):
    def test_launcher_remains_stdlib_only(self):
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "import install.launcher; "
                "print(sorted({name.partition('.')[0] for name in sys.modules} "
                "- set(sys.stdlib_module_names)))",
                str(ROOT),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "['__main__', 'install', 'server']")

    def test_policy_flags_require_enable_dir(self):
        policy_flags = [
            ["--mongrel-kv-require-manifest"],
            ["--mongrel-kv-require-checksum"],
            ["--mongrel-kv-require-system-prompt-sha256"],
            ["--mongrel-kv-require-base-fingerprint"],
            ["--mongrel-kv-strict-bolt-geometry"],
            ["--mongrel-kv-hmac-key-env=MK_HMAC"],
            ["--mongrel-kv-expected-base-fingerprint=" + "a" * 64],
            ["--mongrel-kv-expected-system-prompt-sha256=" + "b" * 64],
        ]
        for flag in policy_flags:
            with (
                self.subTest(flag=flag),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit) as ctx,
            ):
                launcher.parse_args(["serve", "--model", "owner/repo", *flag])
            self.assertEqual(ctx.exception.code, 2)

    def test_golden_mongrel_kv_native_command_lines(self):
        golden = ROOT / "dev/tests/engine/native_command_golden.txt"
        matched = 0
        for line in golden.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            name, opts_text, expected_text = line.split("|")
            name = name.strip()
            if not name.startswith("mongrel_kv_"):
                continue
            matched += 1
            args = _parse_serve_only(opts_text.split())
            self.assertEqual(
                serve_options.engine_argv(args), expected_text.split(), name
            )
        self.assertGreaterEqual(matched, 2)

    def test_repeatable_enable_dir_forwarding(self):
        args = launcher.parse_args(
            [
                "serve",
                "--model",
                "owner/repo",
                "--enable-mongrel-kv-dir=/srv/a",
                "--enable-mongrel-kv-dir=/srv/b",
                "--mongrel-kv-require-manifest",
            ]
        )
        self.assertEqual(args.enable_mongrel_kv_dir, [Path("/srv/a"), Path("/srv/b")])
        argv = serve_options.serve_argv(args)
        self.assertEqual(
            argv,
            [
                "--enable-mongrel-kv-dir=/srv/a",
                "--enable-mongrel-kv-dir=/srv/b",
                "--mongrel-kv-require-manifest",
            ],
        )
        engine = serve_options.engine_argv(args)
        self.assertEqual(
            engine,
            [
                "auto",
                "auto",
                "--enable-mongrel-kv-dir",
                "/srv/a",
                "--enable-mongrel-kv-dir",
                "/srv/b",
                "--mongrel-kv-require-manifest",
                "on",
            ],
        )

    def test_cache_salt_spoofing_escape_and_field_separation(self):
        self.assertNotIn("mongrel_kv_page", request_fields.CHAT_GENERATION_FIELDS)
        self.assertNotIn("mongrel_kv_pages", request_fields.CHAT_GENERATION_FIELDS)
        self.assertEqual(
            request_fields.escape_standard_cache_salt("normal-salt"), "normal-salt"
        )
        self.assertEqual(
            request_fields.escape_standard_cache_salt("mongrelkv:abcd"),
            "standard:mongrelkv:abcd",
        )
        self.assertEqual(
            request_fields.escape_standard_cache_salt("MONGRELKV:ABCD"),
            "standard:MONGRELKV:ABCD",
        )
        internal_key = "mongrelkv:" + "0" * 64
        self.assertNotEqual(
            request_fields.cache_salt({"cache_salt": internal_key}),
            request_fields.cache_salt_from_key(internal_key),
        )

    def test_output_budget_accounts_for_hydrated_mongrel_kv_prefix(self):
        import ctypes
        import itertools

        orig_cdll = ctypes.CDLL

        def linux_cdll(path, *args, **kwargs):
            if "libproc" in str(path):
                return mock.MagicMock()
            return orig_cdll(path, *args, **kwargs)

        with mock.patch.object(ctypes, "CDLL", side_effect=linux_cdll):
            from server import frontend as frontend_mod
            from server.errors import ContextLengthError

            fe = object.__new__(frontend_mod.Frontend)
            fe.sampling_defaults = {}
            fe.default_thinking_token_budget = None
            fe.strict_thinking = "off"
            fe.model_family = "Bolt-E4B"
            fe.reasoning_effort = None
            fe.default_reasoning_effort = None
            fe.mongrel_kv_config = mongrelkv.MongrelKvConfig()
            fe.chat_format = SimpleNamespace(think_header_ids=(), budget_start_ids=())
            fe.call_opening = None
            fe.ids = itertools.count(1)
            fe.backend = SimpleNamespace(
                runtime=SimpleNamespace(
                    capabilities=SimpleNamespace(max_context_tokens=256)
                ),
                supports_mongrel_kv_injection=True,
            )

            # Standard request (prefix_tokens=0) is unaffected.
            self.assertEqual(fe._output_budget(500, [1] * 16, "max_tokens"), 240)
            # Hydrated prefix reduces remaining budget and clamps requested max_tokens.
            self.assertEqual(
                fe._output_budget(500, [1] * 16, "max_tokens", prefix_tokens=200), 40
            )
            self.assertEqual(
                fe._output_budget(None, [1] * 16, "max_tokens", prefix_tokens=200), 40
            )
            # Hydrated prefix + suffix >= max_context fails with ContextLengthError.
            with self.assertRaises(ContextLengthError):
                fe._output_budget(16, [1] * 56, "max_tokens", prefix_tokens=200)

            # End-to-end chat_job wires prepared_mongrel_kv.start_pos + total_tokens.
            prepared_mk = mongrelkv.PreparedMongrelKvPrefix(
                format="MKKV",
                total_tokens=180,
                start_pos=20,
                isolation_key="mongrelkv:" + "a" * 64,
                cache_salt_u128=12345,
                page_sha256s=("a" * 64,),
            )
            fake_prompt = SimpleNamespace(
                tools=None,
                tool_policy=None,
                response_schema=None,
                response_validator=None,
                constrained=False,
                sent_effort=None,
                reasoning_effort=None,
                enable_thinking=False,
                preserve_thinking=False,
                template_effort=None,
                template_kwargs={},
            )
            fake_rendered = SimpleNamespace(
                tokens=[1] * 16,
                images=(),
                image_positions=(),
                videos=(),
                video_positions=(),
                image_urls=(),
                video_urls=(),
                thinking=False,
                turn=None,
                generation_prompt_tokens=0,
                head_tokens=4,
            )
            with (
                mock.patch.object(
                    mongrelkv, "prepare_mongrel_kv_prefix", return_value=prepared_mk
                ),
                mock.patch.object(fe, "_prepare_prompt", return_value=fake_prompt),
                mock.patch.object(fe, "_render_prompt", return_value=fake_rendered),
            ):
                job = fe.chat_job(
                    {
                        "model": "owner/repo",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 500,
                        "mongrel_kv_page": "stub.mkkv",
                    },
                    deadline=1e12,
                    without_slot=lambda: None,
                )
                self.assertEqual(job.max_new_tokens, 40)

                overflow_rendered = SimpleNamespace(**{**fake_rendered.__dict__, "tokens": [1] * 56})
                with (
                    mock.patch.object(fe, "_render_prompt", return_value=overflow_rendered),
                    self.assertRaises(ContextLengthError),
                ):
                    fe.chat_job(
                        {
                            "model": "owner/repo",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 16,
                            "mongrel_kv_page": "stub.mkkv",
                        },
                        deadline=1e12,
                        without_slot=lambda: None,
                    )


class MongrelKvConformanceAndSecurityTests(unittest.TestCase):
    def setUp(self):
        self.conf = _conformance_dir()
        if not self.conf.is_dir():
            self.skipTest(f"conformance dir not found: {self.conf}")
        self.vectors = json.loads((self.conf / "vectors.json").read_text())

    def _base_chat_body(self, page_spec, *, system: str | None = None, multi: bool = False):
        messages = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": "Answer concisely."})
        key = "mongrel_kv_pages" if multi else "mongrel_kv_page"
        return {"model": "owner/repo", "messages": messages, key: page_spec}

    def test_zero_overhead_when_absent_and_disabled_fail_closed(self):
        disabled = mongrelkv.MongrelKvConfig()
        self.assertIsNone(
            mongrelkv.prepare_mongrel_kv_prefix(
                disabled,
                {"model": "owner/repo", "messages": [{"role": "user", "content": "hi"}]},
                family_name="Qwen4-35B-A3B",
                max_context_tokens=262144,
            )
        )
        with self.assertRaises(APIError) as ctx:
            mongrelkv.prepare_mongrel_kv_prefix(
                disabled,
                self._base_chat_body("nonexistent.mkkv"),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "mongrel_kv_disabled")

    def test_all_11_positive_conformance_vectors(self):
        cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(self.conf,),
            strict_bolt_geometry=True,
            kv_format="bf16",
            state_format="fp32",
        )
        family_for_fmt = {
            "MKKV": "Bolt-E4B",
            "MHSP": "Qwen4-35B-A3B",
            "CHSP": "Cascade-3",
        }
        for vec in self.vectors["positive"]:
            with self.subTest(vector=vec["id"]):
                spec = {
                    "path": vec["path"],
                    "expected_crc32": vec["crc32"],
                    "expected_sha256": vec["sha256"],
                }
                prepared = mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body(spec),
                    family_name=family_for_fmt[vec["format"]],
                    max_context_tokens=262144,
                )
                self.assertIsNotNone(prepared)
                self.assertEqual(prepared.format, vec["format"])
                self.assertTrue(prepared.isolation_key.startswith("mongrelkv:"))
                self.assertTrue(prepared.bypass_prefix_cache)
                self.assertTrue(prepared.skip_disk_tier)

    def test_all_24_negative_conformance_vectors(self):
        cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(self.conf,),
            strict_bolt_geometry=True,
            kv_format="bf16",
            state_format="fp32",
        )
        for vec in self.vectors["negative"]:
            with self.subTest(vector=vec["id"]):
                family = "Qwen4-35B-A3B" if vec["format"] == "MHSP" else "Bolt-E4B"
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        cfg,
                        self._base_chat_body(vec["path"]),
                        family_name=family,
                        max_context_tokens=262144,
                    )
                self.assertEqual(ctx.exception.status, 400)
                allowed_codes = (
                    ("invalid_mongrel_kv_page", "mongrel_kv_security_error")
                    if vec.get("expected_error") == "prefix_sha_mismatch"
                    else ("invalid_mongrel_kv_page",)
                )
                self.assertIn(ctx.exception.code, allowed_codes)

    def test_bound_security_bundle_and_negative_security(self):
        bundle = self.vectors["security"]["bound_bundle"]
        sys_prompt = "You are a concise Mindfall conformance assistant."
        # Derive exact system prompt whose SHA-256 matches bound_bundle if needed, or verify via expected_system_prompt_sha256.
        sys_sha = bundle["expected_system_prompt_sha256"]

        with mock.patch.dict(os.environ, {"MK_BUNDLE_KEY": bundle["hmac_key_utf8"]}):
            ns = SimpleNamespace(
                enable_mongrel_kv_dir=[self.conf],
                mongrel_kv_hmac_key_env="MK_BUNDLE_KEY",
                mongrel_kv_expected_base_fingerprint=None,
                mongrel_kv_expected_system_prompt_sha256=sys_sha,
                mongrel_kv_require_manifest=True,
                mongrel_kv_require_checksum=True,
                mongrel_kv_require_system_prompt_sha256=True,
                mongrel_kv_require_base_fingerprint=True,
                mongrel_kv_strict_bolt_geometry=True,
                kv_format="bf16",
                state_format="fp32",
            )
            cfg = mongrelkv.MongrelKvConfig.from_args(
                ns, model_root=self.conf / "security"
            )
        self.assertEqual(cfg.expected_base_fingerprint, bundle["expected_vo_basis_sha256"])
        self.assertTrue(cfg.expected_is_oscar_rv_folded)

        spec = {
            "path": bundle["page_path"],
            "expected_crc32": bundle["expected_crc32"],
            "expected_sha256": bundle["expected_page_sha256"],
        }
        with mock.patch.object(
            mongrelkv, "extract_effective_system_prompt_sha256", return_value=sys_sha
        ):
            prepared = mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body(spec, system=sys_prompt),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
            self.assertEqual(prepared.format, "MKKV")
            self.assertEqual(prepared.total_tokens, 4)

        # System prompt mismatch fails closed (real empty/different system prompt).
        with self.assertRaises(APIError) as ctx:
            mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body(spec, system="different system prompt"),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
        self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # Wrong HMAC key fails closed.
        bad_hmac_cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(self.conf,),
            hmac_key=b"wrong-hmac-key",
            expected_base_fingerprint=bundle["expected_vo_basis_sha256"],
            expected_is_oscar_rv_folded=True,
            expected_system_prompt_sha256=sys_sha,
            require_manifest=True,
        )
        with (
            mock.patch.object(
                mongrelkv, "extract_effective_system_prompt_sha256", return_value=sys_sha
            ),
            self.assertRaises(APIError) as ctx,
        ):
            mongrelkv.prepare_mongrel_kv_prefix(
                bad_hmac_cfg,
                self._base_chat_body(spec),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
        self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # is_oscar_rv_folded mismatch fails closed.
        bad_oscar_cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(self.conf,),
            hmac_key=bundle["hmac_key_utf8"].encode("utf-8"),
            expected_base_fingerprint=bundle["expected_vo_basis_sha256"],
            expected_is_oscar_rv_folded=False,
            expected_system_prompt_sha256=sys_sha,
        )
        with (
            mock.patch.object(
                mongrelkv, "extract_effective_system_prompt_sha256", return_value=sys_sha
            ),
            self.assertRaises(APIError) as ctx,
        ):
            mongrelkv.prepare_mongrel_kv_prefix(
                bad_oscar_cfg,
                self._base_chat_body(spec),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
        self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # Corrupt CRC32 fails closed.
        plain_cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(self.conf,))
        with self.assertRaises(APIError) as ctx:
            mongrelkv.prepare_mongrel_kv_prefix(
                plain_cfg,
                self._base_chat_body(
                    {
                        "path": "negative/mkkv_corrupt_crc32.mkkv",
                        "expected_crc32": bundle["expected_crc32"],
                    }
                ),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
        self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

    def test_posix_confinement_symlinks_traversal_fifo_and_manifest_less_bypass(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            allowed = root / "allowed"
            outside = root / "outside"
            allowed.mkdir()
            outside.mkdir()
            src = self.conf / "positive/mkkv_v1_bf16.mkkv"
            shutil.copyfile(src, allowed / "bare.mkkv")
            shutil.copyfile(src, outside / "secret.mkkv")
            (outside / "secret.manifest.json").write_text('{"captured_token_origin": 0}')
            (allowed / "link.mkkv").symlink_to(outside / "secret.mkkv")
            (allowed / "dirlink").symlink_to(outside)
            shutil.copyfile(src, allowed / "manlink.mkkv")
            (allowed / "manlink.manifest.json").symlink_to(
                outside / "secret.manifest.json"
            )
            os.mkfifo(allowed / "pipe.mkkv", 0o600)

            cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(allowed,))
            for hostile in (
                "../outside/secret.mkkv",
                str(outside / "secret.mkkv"),
                "link.mkkv",
                "dirlink/secret.mkkv",
                "manlink.mkkv",
                "pipe.mkkv",
                "bare.mkkv\x00x",
            ):
                with self.subTest(hostile=hostile), self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        cfg,
                        self._base_chat_body(hostile),
                        family_name="Bolt-E4B",
                        max_context_tokens=131072,
                    )
                self.assertEqual(ctx.exception.status, 400)

            # Manifest-less provenance bypass (expected_is_oscar_rv_folded / expected_system_prompt_sha256) fails closed!
            prov_cfg = mongrelkv.MongrelKvConfig(
                allowed_dirs=(allowed,),
                expected_is_oscar_rv_folded=True,
            )
            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    prov_cfg,
                    self._base_chat_body("bare.mkkv"),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

    def test_p_orig_multipage_composition_and_request_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(
                self.conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv",
                root / "fa22.mkkv",
            )
            shutil.copyfile(
                self.conf / "security/bound_page.raw",
                root / "fa22.raw",
            )
            fa22_manifest = json.loads(
                (self.conf / "security/bound_page.manifest.json").read_text()
            )
            fa22_manifest.pop("manifest_hmac_hex", None)
            fa22_manifest.pop("base_fingerprint", None)
            fa22_manifest.pop("system_prompt_sha256", None)
            fa22_manifest["payload_reference"] = "fa22.mkkv"
            mk_sdk = mongrelkv._load_canonical_sdk()
            fa22_bytes = (root / "fa22.mkkv").read_bytes()
            fa22_page = mk_sdk.parse_mongrelkv_page(fa22_bytes)
            fa22_manifest["layer_set"] = list(fa22_page.layer_ids)
            fa22_manifest["shape"] = [
                len(fa22_page.layers),
                fa22_page.n_tokens,
                fa22_page.n_kv_heads,
            ]
            fa22_manifest["dtype"] = "int4"
            fa22_manifest["quantization"] = "int4_g32"
            fa22_manifest["checksum"] = mk_sdk.compute_combined_page_checksum(
                (root / "fa22.raw").read_bytes(),
                fa22_bytes,
            )
            fa22_manifest["captured_token_origin"] = 10
            (root / "fa22.manifest.json").write_text(json.dumps(fa22_manifest))
            shutil.copyfile(
                self.conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv",
                root / "mixed.mkkv",
            )
            cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(root,))

            # delta_pos == 0 passes even for local layer 22
            ok = mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body({"path": "fa22.mkkv", "pos_offset": 10}),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
            self.assertEqual(ok.start_pos, 10)

            # delta_pos != 0 on local layer 22 fails closed
            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body({"path": "fa22.mkkv", "pos_offset": 14}),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")

            # Contiguous multi-page composition passes; cross-tenant & unknown key fail
            two = mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body(
                    [
                        {"path": "mixed.mkkv", "pos_offset": 0, "tenant_id": "t1"},
                        {"path": "mixed.mkkv", "tenant_id": "t1"},
                    ],
                    multi=True,
                ),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
            self.assertEqual(two.total_tokens, 8)

            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body(
                        [
                            {"path": "mixed.mkkv", "tenant_id": "t1"},
                            {"path": "mixed.mkkv", "tenant_id": "t2"},
                        ],
                        multi=True,
                    ),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body({"path": "mixed.mkkv", "evil_key": 1}),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")

            # Non-text system block, multimodal user message, and enable_thinking=True fail closed!
            for bad_body in (
                {
                    "model": "owner/repo",
                    "messages": [
                        {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                        {"role": "user", "content": "hi"},
                    ],
                    "mongrel_kv_page": "mixed.mkkv",
                },
                {
                    "model": "owner/repo",
                    "messages": [
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                    ],
                    "mongrel_kv_page": "mixed.mkkv",
                },
                {
                    "model": "owner/repo",
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": True,
                    "mongrel_kv_page": "mixed.mkkv",
                },
            ):
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        cfg, bad_body, family_name="Bolt-E4B", max_context_tokens=131072
                    )
                self.assertEqual(ctx.exception.status, 400)

    def test_architecture_and_runtime_matrix(self):
        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(self.conf,), kv_format="bf16", state_format="fp32")
        # CHSP rejected on every Splash model family
        for fam in ("Qwen4-35B-A3B", "Qwen3.8-Flash-Next", "Muse-Glimmer-1.5-30B", "Flint", "Inkling-2-Mini"):
            with self.subTest(fam=fam), self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body("positive/chsp_v2_int8_g32.chsp"),
                    family_name=fam,
                    max_context_tokens=262144,
                )
            self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_architecture")

        # 4-bit KV formats & BF16 recurrent state fail closed with unsupported_mongrel_kv_runtime
        for kv_fmt in ("nvfp4", "q4_gs32_zpf16"):
            bad_kv = mongrelkv.MongrelKvConfig(allowed_dirs=(self.conf,), kv_format=kv_fmt)
            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    bad_kv,
                    self._base_chat_body("positive/mhsp_v2_int8_g32.mhsp"),
                    family_name="Qwen4-35B-A3B",
                    max_context_tokens=262144,
                )
            self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_runtime")

        bad_state = mongrelkv.MongrelKvConfig(
            allowed_dirs=(self.conf,), kv_format="bf16", state_format="bf16"
        )
        with self.assertRaises(APIError) as ctx:
            mongrelkv.prepare_mongrel_kv_prefix(
                bad_state,
                self._base_chat_body("positive/mhsp_v2_int8_g32.mhsp"),
                family_name="Qwen4-35B-A3B",
                max_context_tokens=262144,
            )
        self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_runtime")

    def test_anthropic_and_responses_dialects(self):
        # Anthropic forwards mongrel_kv_page and rejects enabled/adaptive thinking with MongrelKV
        anth_body = {
            "model": "owner/repo",
            "max_tokens": 32,
            "system": "Be brief.",
            "messages": [{"role": "user", "content": "Hello"}],
            "mongrel_kv_page": "positive/mhsp_v2_int8_g32.mhsp",
        }
        chat, _ = anthropic.to_chat_body(anth_body, thinking_resolver=lambda _t: None)
        self.assertEqual(chat["mongrel_kv_page"], "positive/mhsp_v2_int8_g32.mhsp")
        self.assertEqual(
            mongrelkv.extract_effective_system_prompt_sha256(chat),
            hashlib.sha256(b"Be brief.").hexdigest(),
        )

        for thinking_cfg in (
            {"type": "enabled", "budget_tokens": 1024},
            {"type": "adaptive"},
        ):
            with self.assertRaises(APIError) as ctx:
                anthropic.to_chat_body(
                    {**anth_body, "thinking": thinking_cfg},
                    thinking_resolver=lambda _t: None,
                )
            self.assertEqual(ctx.exception.status, 400)

        # Responses forwards mongrel_kv_page and rejects previous_response_id + MongrelKV
        resp_body = {
            "model": "owner/repo",
            "instructions": "Be brief.",
            "input": "Hello",
            "mongrel_kv_page": "positive/mhsp_v2_int8_g32.mhsp",
        }
        r_chat, _ = responses.to_chat_body(
            resp_body, responses.canonical_input(resp_body["input"])
        )
        self.assertEqual(r_chat["mongrel_kv_page"], "positive/mhsp_v2_int8_g32.mhsp")
        self.assertEqual(
            mongrelkv.extract_effective_system_prompt_sha256(r_chat),
            hashlib.sha256(b"Be brief.").hexdigest(),
        )

        with self.assertRaises(APIError) as ctx:
            responses.prepare(
                SimpleNamespace(),
                {**resp_body, "previous_response_id": "resp_abc123"},
                deadline=1e12,
                reserve_input=lambda _n: None,
            )
        self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")

    def test_frontend_fail_closed_runtime_boundary_and_completions_reject(self):
        # Verify Frontend.prepare_completion & Frontend.chat_job without requiring macOS libproc.
        import ctypes

        orig_cdll = ctypes.CDLL

        def linux_cdll(path, *args, **kwargs):
            if "libproc" in str(path):
                return mock.MagicMock()
            return orig_cdll(path, *args, **kwargs)

        with mock.patch.object(ctypes, "CDLL", side_effect=linux_cdll):
            from server import frontend as frontend_mod

            # Build a lightweight Frontend shell to exercise prepare_completion & chat_job guards.
            fe_disabled = object.__new__(frontend_mod.Frontend)
            fe_disabled.mongrel_kv_config = mongrelkv.MongrelKvConfig()
            fe_disabled.model_family = "Qwen4-35B-A3B"
            fe_disabled.backend = SimpleNamespace(
                runtime=SimpleNamespace(
                    capabilities=SimpleNamespace(max_context_tokens=262144)
                ),
                supports_mongrel_kv_injection=False,
            )
            with self.assertRaises(APIError) as ctx:
                fe_disabled.prepare_completion(
                    {"prompt": "hi", "mongrel_kv_page": "positive/mhsp_v1.mhsp"},
                    deadline=1e12,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_disabled")

            fe_enabled = object.__new__(frontend_mod.Frontend)
            fe_enabled.mongrel_kv_config = mongrelkv.MongrelKvConfig(
                allowed_dirs=(self.conf,), kv_format="bf16", state_format="fp32"
            )
            fe_enabled.model_family = "Qwen4-35B-A3B"
            fe_enabled.reasoning_effort = None
            fe_enabled.default_reasoning_effort = None
            fe_enabled.backend = fe_disabled.backend

            # /v1/completions rejects MongrelKV even when enabled (no system prompt boundary).
            with self.assertRaises(APIError) as ctx:
                fe_enabled.prepare_completion(
                    {"prompt": "hi", "mongrel_kv_page": "positive/mhsp_v1.mhsp"},
                    deadline=1e12,
                )
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")

            # Server-level --reasoning-effort=high conflicts with MongrelKV injection.
            fe_enabled.reasoning_effort = "high"
            with self.assertRaises(APIError) as ctx:
                fe_enabled.chat_job(
                    self._base_chat_body("positive/mhsp_v2_int8_g32.mhsp"),
                    deadline=1e12,
                    without_slot=lambda: None,
                )
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")
            fe_enabled.reasoning_effort = None

            # chat_job validates MHSP fully, then fails closed when backend lacks live Metal injection!
            with self.assertRaises(APIError) as ctx:
                fe_enabled.chat_job(
                    self._base_chat_body("positive/mhsp_v2_int8_g32.mhsp"),
                    deadline=1e12,
                    without_slot=lambda: None,
                )
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_runtime")

            # Even if a backend advertised live injection, rendered.thinking=True MUST fail closed!
            fe_live = object.__new__(frontend_mod.Frontend)
            fe_live.mongrel_kv_config = fe_enabled.mongrel_kv_config
            fe_live.model_family = "Qwen4-35B-A3B"
            fe_live.reasoning_effort = None
            fe_live.default_reasoning_effort = "high"
            fe_live.default_thinking_token_budget = None
            fe_live.sampling_defaults = {}
            fe_live.chat_format = SimpleNamespace(think_header_ids=())
            fe_live.backend = SimpleNamespace(
                runtime=SimpleNamespace(
                    capabilities=SimpleNamespace(max_context_tokens=262144)
                ),
                supports_mongrel_kv_injection=True,
            )
            fake_prompt = SimpleNamespace(
                tools=None,
                tool_policy=None,
                response_schema=None,
                response_validator=None,
                constrained=False,
                reasoning_effort="high",
                enable_thinking=None,
                preserve_thinking=None,
                template_effort=None,
                template_kwargs={},
            )
            fake_rendered = SimpleNamespace(
                tokens=[1, 2, 3],
                images=[],
                image_positions=[],
                thinking=True,
                videos=[],
                video_positions=[],
                answering=False,
                turn=None,
                generation_prompt_tokens=0,
                head_tokens=0,
            )
            with (
                mock.patch.object(fe_live, "_prepare_prompt", return_value=fake_prompt),
                mock.patch.object(fe_live, "_render_prompt", return_value=fake_rendered),
                self.assertRaises(APIError) as ctx,
            ):
                fe_live.chat_job(
                    self._base_chat_body("positive/mhsp_v2_int8_g32.mhsp"),
                    deadline=1e12,
                    without_slot=lambda: None,
                )
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")
            # Server default_reasoning_effort was forced down to none / enable_thinking=False before render.
            self.assertEqual(fake_prompt.reasoning_effort, "none")
            self.assertIs(fake_prompt.enable_thinking, False)

    def test_round2_audit_regressions(self):
        # [P0-2] Symlinked --enable-mongrel-kv-dir (e.g. macOS /tmp -> /private/tmp) succeeds cleanly
        # while symlinks INSIDE the allowlisted directory still fail closed!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_pages = root / "real_pages"
            outside = root / "outside"
            real_pages.mkdir()
            outside.mkdir()
            link_pages = root / "pages_symlink"
            link_pages.symlink_to(real_pages)
            shutil.copyfile(
                self.conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv",
                real_pages / "ok.mkkv",
            )
            shutil.copyfile(
                self.conf / "positive/mkkv_v1_bf16.mkkv",
                outside / "secret.mkkv",
            )
            (real_pages / "inner_link.mkkv").symlink_to(outside / "secret.mkkv")

            cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(link_pages,), kv_format="bf16")
            prep = mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body("ok.mkkv"),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
            self.assertEqual(prep.format, "MKKV")
            self.assertEqual(prep.total_tokens, 4)

            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body("inner_link.mkkv"),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # [P1-2] Explicit raw_path works cleanly without sibling <stem>.raw & rejects tampered raw!
        bundle = self.vectors["security"]["bound_bundle"]
        sys_sha = bundle["expected_system_prompt_sha256"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(self.conf / bundle["page_path"], root / "doc.mkkv")
            shutil.copyfile(self.conf / bundle["manifest_path"], root / "custom.manifest.json")
            shutil.copyfile(self.conf / bundle["raw_path"], root / "separate.raw")
            (root / "tampered.raw").write_bytes(b"corrupted raw bytes")

            cfg = mongrelkv.MongrelKvConfig(
                allowed_dirs=(root,),
                hmac_key=bundle["hmac_key_utf8"].encode("utf-8"),
                expected_base_fingerprint=bundle["expected_vo_basis_sha256"],
                expected_is_oscar_rv_folded=True,
                require_manifest=True,
                require_checksum=True,
                kv_format="bf16",
            )
            with mock.patch.object(
                mongrelkv, "extract_effective_system_prompt_sha256", return_value=sys_sha
            ):
                ok = mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body(
                        {
                            "path": "doc.mkkv",
                            "manifest_path": "custom.manifest.json",
                            "raw_path": "separate.raw",
                        }
                    ),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
                self.assertEqual(ok.total_tokens, 4)
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        cfg,
                        self._base_chat_body(
                            {
                                "path": "doc.mkkv",
                                "manifest_path": "custom.manifest.json",
                                "raw_path": "tampered.raw",
                            }
                        ),
                        family_name="Bolt-E4B",
                        max_context_tokens=131072,
                    )
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # [P0-3] Closed manifest schema, duplicate keys, unbound HMAC, strict bool, >4 MiB cap!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(self.conf / bundle["page_path"], root / "p.mkkv")
            shutil.copyfile(self.conf / bundle["raw_path"], root / "p.raw")
            (root / "dup.manifest.json").write_text('{"memory_id":1,"\\u006demory_id":2}')
            (root / "unk.manifest.json").write_text(
                '{"vo_basis_sha256":"' + bundle["expected_vo_basis_sha256"] + '"}'
            )
            (root / "str_bool.manifest.json").write_text(
                json.dumps(
                    {
                        "base_fingerprint": {
                            "schema": "mindfall.base_vo_fingerprint.v2",
                            "vo_basis_sha256": bundle["expected_vo_basis_sha256"],
                            "is_oscar_rv_folded": "false",
                        }
                    }
                )
            )
            (root / "huge.manifest.json").write_bytes(
                b'{"payload_reference":"' + b"a" * (4 * 1024 * 1024 + 16) + b'"}'
            )
            plain_cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(root,), kv_format="bf16")
            for bad_man, expected_code in (
                ("dup.manifest.json", "mongrel_kv_security_error"),
                ("unk.manifest.json", "mongrel_kv_security_error"),
                ("str_bool.manifest.json", "mongrel_kv_security_error"),
                ("huge.manifest.json", "invalid_mongrel_kv_page"),
            ):
                with self.subTest(bad_man=bad_man), self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        plain_cfg,
                        self._base_chat_body({"path": "p.mkkv", "manifest_path": bad_man}),
                        family_name="Bolt-E4B",
                        max_context_tokens=131072,
                    )
                self.assertEqual(ctx.exception.code, expected_code)

            if (self.conf / "security/unbound_hmac_manifest.json").is_file():
                hmac_cfg = mongrelkv.MongrelKvConfig(
                    allowed_dirs=(self.conf,),
                    hmac_key=bundle["hmac_key_utf8"].encode("utf-8"),
                    kv_format="bf16",
                )
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        hmac_cfg,
                        self._base_chat_body(
                            {
                                "path": bundle["page_path"],
                                "manifest_path": "security/unbound_hmac_manifest.json",
                                "raw_path": bundle["raw_path"],
                            }
                        ),
                        family_name="Bolt-E4B",
                        max_context_tokens=131072,
                    )
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # [P0-4] Hybrid captured_token_origin != 0 & 4 hybrid envelope fingerprints!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copyfile(self.conf / "positive/mhsp_v1.mhsp", root / "h.mhsp")
            shutil.copyfile(self.conf / "security/bound_page.raw", root / "h.raw")
            shutil.copyfile(self.conf / "positive/chsp_v1.chsp", root / "c.chsp")
            shutil.copyfile(self.conf / "security/bound_page.raw", root / "c.raw")
            base_man = json.loads(
                (self.conf / "security/bound_page.manifest.json").read_text()
            )
            base_man.pop("manifest_hmac_hex", None)
            base_man.pop("base_fingerprint", None)
            base_man.pop("system_prompt_sha256", None)
            mk_sdk = mongrelkv._load_canonical_sdk()
            for fname, rname, rep_kind, origin, out_name in (
                ("h.mhsp", "h.raw", "qwen4_hybrid_state", 5, "bad_origin_h.manifest.json"),
                ("c.chsp", "c.raw", "cascade_hybrid_state", 5, "bad_origin_c.manifest.json"),
                ("h.mhsp", "h.raw", "qwen4_hybrid_state", 0, "ok_origin.manifest.json"),
            ):
                m = dict(base_man)
                m["representation_kind"] = rep_kind
                m["payload_reference"] = fname
                m["checksum"] = mk_sdk.compute_combined_page_checksum(
                    (root / rname).read_bytes(),
                    (root / fname).read_bytes(),
                )
                m["captured_token_origin"] = origin
                (root / out_name).write_text(json.dumps(m))

            cfg = mongrelkv.MongrelKvConfig(
                allowed_dirs=(root,), kv_format="bf16", state_format="fp32"
            )
            for fname, fam, bad_man in (
                ("h.mhsp", "Qwen4-35B-A3B", "bad_origin_h.manifest.json"),
                ("c.chsp", "Cascade-3", "bad_origin_c.manifest.json"),
            ):
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        cfg,
                        self._base_chat_body(
                            {"path": fname, "manifest_path": bad_man}
                        ),
                        family_name=fam,
                        max_context_tokens=262144,
                    )
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

            ok_mhsp = mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body(
                    {"path": "h.mhsp", "manifest_path": "ok_origin.manifest.json"}
                ),
                family_name="Qwen4-35B-A3B",
                max_context_tokens=262144,
            )
            env = ok_mhsp.decoded_pages[0].envelope
            all4_cfg = mongrelkv.MongrelKvConfig(
                allowed_dirs=(root,),
                kv_format="bf16",
                state_format="fp32",
                expected_model_fingerprint=env.model_fingerprint.hex(),
                expected_tokenizer_fingerprint=env.tokenizer_fingerprint.hex(),
                expected_adapter_fingerprint=env.adapter_fingerprint.hex(),
                expected_prefix_token_sha256=env.prefix_token_sha256.hex(),
            )
            self.assertEqual(
                mongrelkv.prepare_mongrel_kv_prefix(
                    all4_cfg,
                    self._base_chat_body("h.mhsp"),
                    family_name="Qwen4-35B-A3B",
                    max_context_tokens=262144,
                ).format,
                "MHSP",
            )
            for field in (
                "expected_model_fingerprint",
                "expected_tokenizer_fingerprint",
                "expected_adapter_fingerprint",
                "expected_prefix_token_sha256",
            ):
                bad_val = "f" * 64 if getattr(all4_cfg, field) != "f" * 64 else "0" * 64
                bad_cfg = mongrelkv.MongrelKvConfig(
                    allowed_dirs=(root,),
                    kv_format="bf16",
                    state_format="fp32",
                    **{field: bad_val},
                )
                with self.subTest(field=field), self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        bad_cfg,
                        self._base_chat_body("h.mhsp"),
                        family_name="Qwen4-35B-A3B",
                        max_context_tokens=262144,
                    )
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # [P1-1] All thinking / reasoning bypass fields fail closed!
        cfg_conf = mongrelkv.MongrelKvConfig(allowed_dirs=(self.conf,), kv_format="bf16")
        for extra_fields in (
            {"enable_thinking": "true"},
            {"chat_template_kwargs": {"enable_thinking": True}},
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
            {"preserve_thinking": True},
            {"thinking_token_budget": 1024},
            {"thinking_token_budget": -1},
            {"reasoning_effort": "low"},
        ):
            with self.subTest(extra_fields=extra_fields), self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg_conf,
                    {
                        **self._base_chat_body("positive/mkkv_v1_bf16.mkkv"),
                        **extra_fields,
                    },
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")

        # [P1-3] Exact normative §5 isolation salt matches conformance golden & C++ 128-bit salt!
        csg = self.vectors["security"].get("cache_salt_golden")
        if csg is not None:
            iso_key, salt_u128 = mongrelkv._compute_isolation_key(
                tenant_id=csg["tenant_id"],
                page_sha256s=tuple(csg["page_sha256s"]),
                system_prompt_sha256=csg["system_prompt_sha256"],
                base_fingerprint=csg["base_fingerprint"],
                start_pos=csg["pos_offset"],
            )
            self.assertEqual(iso_key, csg["expected_salt"])
            digest = bytes.fromhex(iso_key.removeprefix("mongrelkv:"))
            self.assertEqual(salt_u128, int.from_bytes(digest[:16], "little"))
            with self.assertRaises(APIError) as ctx:
                mongrelkv._compute_isolation_key(
                    tenant_id="bad\x00tenant",
                    page_sha256s=tuple(csg["page_sha256s"]),
                    system_prompt_sha256=csg["system_prompt_sha256"],
                    base_fingerprint=csg["base_fingerprint"],
                    start_pos=0,
                )
            self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

        # [P1-4] Muse-Glimmer 52-layer geometry check rejects Bolt E4B (hd=512) & accepts Muse (hd=128)!
        with self.assertRaises(APIError) as ctx:
            mongrelkv.prepare_mongrel_kv_prefix(
                cfg_conf,
                self._base_chat_body("positive/mkkv_v1_bf16.mkkv"),
                family_name="Muse-Glimmer-1.5-30B",
                max_context_tokens=1048576,
            )
        self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_architecture")

        import numpy as np
        import mongrelkv as mk_sdk

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            zeros = np.zeros((2, 2, 128), dtype=np.float32)
            muse_blob = mk_sdk.encode_mkkv_v1(
                scope="donor_23_only",
                quant=mk_sdk.KvQuantKind.BF16,
                n_tokens=2,
                layers_kv={23: (zeros, zeros)},
                n_kv_heads=2,
                strict_bolt_geometry=False,
            )
            (root / "muse.mkkv").write_bytes(muse_blob)
            muse_cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(root,), kv_format="bf16")
            prep_muse = mongrelkv.prepare_mongrel_kv_prefix(
                muse_cfg,
                self._base_chat_body("muse.mkkv"),
                family_name="Muse-Glimmer-1.5-30B",
                max_context_tokens=1048576,
            )
            self.assertEqual(prep_muse.format, "MKKV")
            self.assertEqual(len(prep_muse.unpopulated_swa_layers), 39)
            self.assertNotIn(23, prep_muse.unpopulated_swa_layers)
            # Same hd=128 page fails closed on Bolt-E4B (expects global head_dim=512).
            with self.assertRaises(APIError) as ctx:
                mongrelkv.prepare_mongrel_kv_prefix(
                    muse_cfg,
                    self._base_chat_body("muse.mkkv"),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                )
            self.assertEqual(ctx.exception.code, "unsupported_mongrel_kv_architecture")

            # Direct thinking/reasoning/output_config/budget fields fail closed on Chat bodies.
            for extra_thinking in (
                {"thinking": {"type": "enabled", "budget_tokens": 512}},
                {"reasoning": {"effort": "high"}},
                {"output_config": {"effort": "medium"}},
                {"budget_tokens": 256},
            ):
                bad_body = {**self._base_chat_body("muse.mkkv"), **extra_thinking}
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        muse_cfg,
                        bad_body,
                        family_name="Muse-Glimmer-1.5-30B",
                        max_context_tokens=1048576,
                    )
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_request")

    def test_fast_path_mkkv_skips_fp32_decode_and_supports_lazy_materialize(self):
        import numpy as np

        mk_sdk = mongrelkv._load_canonical_sdk()
        cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(self.conf,),
            strict_bolt_geometry=True,
            kv_format="bf16",
            state_format="fp32",
        )
        mkkv_vecs = [v for v in self.vectors["positive"] if v["format"] == "MKKV"]
        self.assertEqual(len(mkkv_vecs), 5)

        for vec in mkkv_vecs:
            with self.subTest(vector=vec["id"]):
                spec = {
                    "path": vec["path"],
                    "expected_crc32": vec["crc32"],
                    "expected_sha256": vec["sha256"],
                }
                body = self._base_chat_body(spec)

                # Default forwarding path (decode_tensors=False) MUST NOT unpack MKKV to FP32,
                # and MUST compute CRC32 strictly once per blob.
                import importlib

                mk_mkkv_mod = importlib.import_module("mongrelkv.mkkv")
                mk_sec_mod = importlib.import_module("mongrelkv.security")
                crc_spy = mock.MagicMock(wraps=mk_sec_mod.compute_crc32)
                with (
                    mock.patch.object(
                        mk_sdk,
                        "parse_mkkv",
                        side_effect=AssertionError("eager parse_mkkv must not run on fast path"),
                    ),
                    mock.patch.object(
                        mk_mkkv_mod,
                        "parse_mkkv",
                        side_effect=AssertionError("eager parse_mkkv must not run on fast path"),
                    ),
                    mock.patch.object(
                        mk_mkkv_mod,
                        "dequantize_mkkv_tensor",
                        side_effect=AssertionError("FP32 dequant must not run on fast path"),
                    ),
                    mock.patch.object(mk_sec_mod, "compute_crc32", side_effect=crc_spy),
                ):
                    fast = mongrelkv.prepare_mongrel_kv_prefix(
                        cfg,
                        body,
                        family_name="Bolt-E4B",
                        max_context_tokens=131072,
                    )
                self.assertEqual(crc_spy.call_count, 1)
                self.assertEqual(fast.format, "MKKV")
                self.assertEqual(len(fast.decoded_pages), 1)
                vpage = fast.decoded_pages[0]
                self.assertIsInstance(vpage, mongrelkv.ValidatedMkkvPage)
                self.assertEqual(vpage.version, vec["version"])
                self.assertEqual(vpage.n_tokens, vec["n_tokens"])

                # Lazy materialization & explicit decode_tensors=True return identical FP32 tensors.
                materialized = fast.materialize_pages()
                eager = mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    body,
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                    decode_tensors=True,
                )
                self.assertEqual(fast.isolation_key, eager.isolation_key)
                self.assertEqual(fast.cache_salt_u128, eager.cache_salt_u128)
                self.assertEqual(fast.page_sha256s, eager.page_sha256s)
                self.assertEqual(fast.unpopulated_swa_layers, eager.unpopulated_swa_layers)

                mat_page = materialized[0]
                eager_page = eager.decoded_pages[0]
                self.assertIsInstance(mat_page, mk_sdk.MongrelKVPage)
                self.assertIsInstance(eager_page, mk_sdk.MongrelKVPage)
                self.assertEqual(mat_page.layer_ids, eager_page.layer_ids)
                for ml, el in zip(mat_page.layers, eager_page.layers, strict=True):
                    self.assertTrue(np.array_equal(ml.k, el.k))
                    self.assertTrue(np.array_equal(ml.v, el.v))

    def test_fast_path_mkkv_manifest_cross_checks_and_binary_rejections(self):
        import struct
        import numpy as np

        mk_sdk = mongrelkv._load_canonical_sdk()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = mongrelkv.MongrelKvConfig(
                allowed_dirs=(root,),
                strict_bolt_geometry=True,
                kv_format="bf16",
            )

            # 1. Manifest cross-checks on fast path (representation_kind, layer_set, quant, dtype, shape).
            bound = self.vectors["security"]["bound_bundle"]
            shutil.copyfile(self.conf / bound["page_path"], root / "bound.mkkv")
            shutil.copyfile(self.conf / bound["raw_path"], root / "bound.raw")
            base_man = json.loads((self.conf / bound["manifest_path"]).read_text())
            base_man.pop("manifest_hmac_hex", None)
            base_man.pop("system_prompt_sha256", None)
            base_man.pop("base_fingerprint", None)
            (root / "good.manifest.json").write_text(json.dumps(base_man))

            ok = mongrelkv.prepare_mongrel_kv_prefix(
                cfg,
                self._base_chat_body({"path": "bound.mkkv", "manifest_path": "good.manifest.json"}),
                family_name="Bolt-E4B",
                max_context_tokens=131072,
            )
            self.assertIsInstance(ok.decoded_pages[0], mongrelkv.ValidatedMkkvPage)

            manifest_mutations = (
                ("bad_rep", {"representation_kind": "qwen4_hybrid_state"}),
                ("bad_layers", {"layer_set": [5, 11, 17]}),
                ("bad_layers_type", {"layer_set": [5, True, 17, 23]}),
                ("bad_quant", {"quantization": "bf16"}),
                ("bad_dtype", {"dtype": "bf16"}),
                ("bad_shape", {"shape": [4, 999, 2]}),
            )
            for tag, patch in manifest_mutations:
                with self.subTest(manifest_mutation=tag):
                    bad_man = {**base_man, **patch}
                    mname = f"{tag}.manifest.json"
                    (root / mname).write_text(json.dumps(bad_man))
                    with self.assertRaises(APIError) as ctx:
                        mongrelkv.prepare_mongrel_kv_prefix(
                            cfg,
                            self._base_chat_body({"path": "bound.mkkv", "manifest_path": mname}),
                            family_name="Bolt-E4B",
                            max_context_tokens=131072,
                        )
                    self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

            # CRC32 and SHA-256 mismatches fail closed with security error on fast path.
            for bad_spec in (
                {"path": "bound.mkkv", "manifest_path": "good.manifest.json", "expected_crc32": 0x12345678},
                {"path": "bound.mkkv", "manifest_path": "good.manifest.json", "expected_sha256": "0" * 64},
            ):
                with self.assertRaises(APIError) as ctx:
                    mongrelkv.prepare_mongrel_kv_prefix(
                        cfg,
                        self._base_chat_body(bad_spec),
                        family_name="Bolt-E4B",
                        max_context_tokens=131072,
                    )
                self.assertEqual(ctx.exception.code, "mongrel_kv_security_error")

            # 2. Binary tensor invariant rejections without FP32 unpacking.
            # BF16 large layer (>65536 elements to cover multi-chunk L2 scratch path): NaN & -Inf.
            t_bf16 = 80  # 80 * 2 * 512 = 81920 > 65536
            bf16_arr = np.full((t_bf16, 2, 512), 0.25, dtype=np.float32)
            bf16_blob = mk_sdk.encode_mkkv_v1(
                scope="donor_23_only",
                quant=mk_sdk.KvQuantKind.BF16,
                n_tokens=t_bf16,
                layers_kv={23: (bf16_arr, bf16_arr)},
                strict_bolt_geometry=True,
            )
            (root / "bf16_ok.mkkv").write_bytes(bf16_blob)
            self.assertEqual(
                mongrelkv.prepare_mongrel_kv_prefix(
                    cfg,
                    self._base_chat_body("bf16_ok.mkkv"),
                    family_name="Bolt-E4B",
                    max_context_tokens=131072,
                ).total_tokens,
                t_bf16,
            )
            # Corrupt BF16 element near the end of second 65536-elem chunk (header=20, desc=22).
            k_off = mk_sdk.MKKV_HEADER_BYTES + mk_sdk.MKKV_V1_LAYER_DESC_BYTES
            for label, bad_u16 in (("bf16_nan", 0x7FC0), ("bf16_ninf", 0xFF80)):
                with self.subTest(corruption=label):
                    corrupt = bytearray(bf16_blob)
                    struct.pack_into("<H", corrupt, k_off + 70000 * 2, bad_u16)
                    (root / f"{label}.mkkv").write_bytes(corrupt)
                    with self.assertRaises(APIError) as ctx:
                        mongrelkv.prepare_mongrel_kv_prefix(
                            cfg,
                            self._base_chat_body(f"{label}.mkkv"),
                            family_name="Bolt-E4B",
                            max_context_tokens=131072,
                        )
                    self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")

            # INT8_G32 corruptions: -128 byte, neg scale, -0.0 scale, zero-scale-nonzero-q, NaN scale.
            i8_arr = np.linspace(-1.0, 1.0, 4 * 2 * 512, dtype=np.float32).reshape(4, 2, 512)
            i8_blob = mk_sdk.encode_mkkv_v1(
                scope="donor_23_only",
                quant=mk_sdk.KvQuantKind.INT8_G32,
                n_tokens=4,
                layers_kv={23: (i8_arr, i8_arr)},
                strict_bolt_geometry=True,
            )
            n_el_i8 = 4 * 2 * 512
            ks_off_i8 = k_off + 2 * n_el_i8
            i8_cases = [
                ("i8_minus128", lambda b: b.__setitem__(k_off + 11, 0x80)),
                ("i8_neg_scale", lambda b: struct.pack_into("<H", b, ks_off_i8, 0xBC00)),
                ("i8_neg_zero_scale", lambda b: struct.pack_into("<H", b, ks_off_i8, 0x8000)),
                ("i8_nan_scale", lambda b: struct.pack_into("<H", b, ks_off_i8, 0x7E00)),
                (
                    "i8_zero_scale_nonzero_q",
                    lambda b: (
                        struct.pack_into("<H", b, ks_off_i8, 0x0000),
                        b.__setitem__(k_off + 3, 1),
                    ),
                ),
            ]
            for label, mutator in i8_cases:
                with self.subTest(corruption=label):
                    corrupt = bytearray(i8_blob)
                    mutator(corrupt)
                    (root / f"{label}.mkkv").write_bytes(corrupt)
                    with self.assertRaises(APIError) as ctx:
                        mongrelkv.prepare_mongrel_kv_prefix(
                            cfg,
                            self._base_chat_body(f"{label}.mkkv"),
                            family_name="Bolt-E4B",
                            max_context_tokens=131072,
                        )
                    self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")

            # INT4_G32 +Inf scale, trailing byte, truncated payload, and v2 quant_id=0.
            i4_blob = mk_sdk.encode_mkkv_v1(
                scope="donor_23_only",
                quant=mk_sdk.KvQuantKind.INT4_G32,
                n_tokens=4,
                layers_kv={23: (i8_arr, i8_arr)},
                strict_bolt_geometry=True,
            )
            ks_off_i4 = k_off + 2 * (n_el_i8 // 2)
            v2_blob = mk_sdk.encode_mkkv_v2(
                scope="donor_23_only",
                n_tokens=4,
                layers_kv={23: (i8_arr, i8_arr)},
                layer_quants={23: mk_sdk.KvQuantKind.INT4_G32},
                strict_bolt_geometry=True,
            )
            other_corrupts = [
                ("i4_inf_scale", bytearray(i4_blob)),
                ("trailing_byte", bytearray(i4_blob) + b"\x00"),
                ("truncated_byte", bytearray(i4_blob[:-1])),
                ("v2_quant0", bytearray(v2_blob)),
            ]
            struct.pack_into("<H", other_corrupts[0][1], ks_off_i4, 0x7C00)
            other_corrupts[3][1][mk_sdk.MKKV_HEADER_BYTES + 4] = 0
            for label, payload in other_corrupts:
                with self.subTest(corruption=label):
                    (root / f"{label}.mkkv").write_bytes(payload)
                    with self.assertRaises(APIError) as ctx:
                        mongrelkv.prepare_mongrel_kv_prefix(
                            cfg,
                            self._base_chat_body(f"{label}.mkkv"),
                            family_name="Bolt-E4B",
                            max_context_tokens=131072,
                        )
                    self.assertEqual(ctx.exception.code, "invalid_mongrel_kv_page")


if __name__ == "__main__":
    unittest.main()
