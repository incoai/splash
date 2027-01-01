"""Opt-in MongrelKV binary page validation, security policy, and prefix isolation for Splash.

Delegates binary wire decoding, integrity checks, HMAC verification, and RoPE rebasing
directly to the canonical `mongrelkv` Python library (zero duplicated codec).
Zero overhead and zero SDK imports when requests omit `mongrel_kv_page` / `mongrel_kv_pages`.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import importlib
import json
import os
import re
import stat
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import APIError

_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_ALLOWED_SPEC_KEYS = frozenset(
    {
        "path",
        "manifest_path",
        "raw_path",
        "pos_offset",
        "expected_crc32",
        "expected_sha256",
        "expected_system_prompt_sha256",
        "expected_base_fingerprint",
        "expected_model_fingerprint",
        "expected_tokenizer_fingerprint",
        "expected_adapter_fingerprint",
        "expected_prefix_token_sha256",
        "tenant_id",
    }
)
_MANIFEST_ALLOWED_KEYS = frozenset(
    {
        "memory_id",
        "revision_id",
        "parent_id",
        "lineage_id",
        "principal_scope",
        "policy_generation",
        "transaction_generation",
        "valid_from_ts",
        "valid_to_ts",
        "content_hash",
        "source_byte_ranges",
        "tokenizer_fingerprint",
        "token_ids",
        "byte_token_map",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "adapter_fingerprint",
        "layer_set",
        "shape",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
        "manifest_hmac_hex",
        "manifest_schema",
        "ordered_revisions",
        "prefix_token_sha256",
        "n_pos",
        "tmax",
        "enable_thinking",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "chunk_spans",
        "rank0_chunk_id",
        "chunk_layout_unknown",
        "constituent_memory_ids",
        "captured_token_origin",
        "base_fingerprint",
    }
)
_BASE_FINGERPRINT_ALLOWED_KEYS = frozenset(
    {
        "schema",
        "base_model_name_or_path",
        "vo_basis_sha256",
        "is_oscar_rv_folded",
        "rotation_kind",
        "rotation_layers",
        "rotation_sha256",
    }
)
_ORDERED_REVISION_ALLOWED_KEYS = frozenset(
    {
        "memory_id",
        "revision_id",
        "lineage_id",
        "content_hash",
        "valid_from_ts",
        "valid_to_ts",
        "repo_id",
    }
)
_CHUNK_SPAN_ALLOWED_KEYS = frozenset({"id", "start", "end"})
_SUPPORTED_BASE_FP_SCHEMAS = frozenset(
    {"mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"}
)
_SUPPORTED_KV_FORMATS = frozenset({"int8", "bf16"})


@dataclass(frozen=True)
class _MkkvFamilyGeometry:
    num_layers: int
    global_layers: frozenset[int]
    n_kv_heads: int
    global_head_dim: int
    local_head_dim: int


_MKKV_FAMILY_GEOMETRY: dict[str, _MkkvFamilyGeometry] = {
    "Bolt-E4B": _MkkvFamilyGeometry(
        num_layers=24,
        global_layers=frozenset({5, 11, 17, 23}),
        n_kv_heads=2,
        global_head_dim=512,
        local_head_dim=256,
    ),
    "Muse-Glimmer-1.5-30B": _MkkvFamilyGeometry(
        num_layers=52,
        global_layers=frozenset(lid for lid in range(52) if lid % 4 == 3),
        n_kv_heads=2,
        global_head_dim=128,
        local_head_dim=128,
    ),
}
_MHSP_FAMILIES = frozenset(
    {
        "Qwen4-35B-A3B",
        "Qwen3.8-Flash-Next",
        "Qwen3.8-27B",
        "Qwen3.6-35B-A3B",
        "Qwen3.5-122B-A10B",
    }
)
_CHSP_FAMILIES = frozenset({"Cascade-3"})


def has_mongrel_kv_fields(body: Any) -> bool:
    """Fast O(1) check so standard non-MongrelKV requests incur zero overhead."""
    if not isinstance(body, dict):
        return False
    return (
        body.get("mongrel_kv_page") is not None
        or body.get("mongrel_kv_pages") is not None
    )


def _load_canonical_sdk():
    """Lazily load the canonical `mongrelkv` package only when MongrelKV is actively used."""
    try:
        return importlib.import_module("mongrelkv")
    except ModuleNotFoundError as error:
        raise APIError(
            500,
            "canonical mongrelkv Python package is required to serve MongrelKV requests",
            "mongrel_kv_sdk_unavailable",
        ) from error


def _require_posix_confinement_flags() -> tuple[int, int, int]:
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_nofollow is None or o_directory is None:
        raise APIError(
            500,
            "descriptor-pinned O_NOFOLLOW/O_DIRECTORY confinement is unsupported on this platform",
            "mongrel_kv_security_error",
        )
    o_cloexec = getattr(os, "O_CLOEXEC", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    return (
        os.O_RDONLY | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_nonblock | o_cloexec,
    )


def _validate_confined_rel_parts(raw_path: str) -> tuple[str, ...]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise APIError(
            400,
            "MongrelKV path must be a non-empty relative path",
            "mongrel_kv_security_error",
        )
    if (
        "\x00" in raw_path
        or "\\" in raw_path
        or raw_path.startswith("~")
        or raw_path.startswith("/")
        or raw_path.endswith("/")
    ):
        raise APIError(
            400,
            f"MongrelKV path must be a safe relative path without '..': {raw_path!r}",
            "mongrel_kv_security_error",
        )
    parts = raw_path.split("/")
    if not parts or any(seg in ("..", ".", "") for seg in parts):
        raise APIError(
            400,
            f"MongrelKV path must be a safe relative path without '..': {raw_path!r}",
            "mongrel_kv_security_error",
        )
    return tuple(parts)


def _read_fd_bounded_regular(fd: int, max_bytes: int, label: str) -> bytes:
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise APIError(
                400, f"refusing non-regular file: {label}", "mongrel_kv_security_error"
            )
        if st.st_size > max_bytes:
            raise APIError(
                400,
                f"MongrelKV file exceeds maximum size ({max_bytes} bytes): {label}",
                "invalid_mongrel_kv_page",
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            blob = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(blob) > max_bytes:
        raise APIError(
            400,
            f"MongrelKV file exceeded maximum size ({max_bytes} bytes): {label}",
            "invalid_mongrel_kv_page",
        )
    return blob


def _open_confined_parent_dirfd(allowed_dir: Path, raw_path: str) -> tuple[int, str]:
    root_dir_flags, step_dir_flags, _ = _require_posix_confinement_flags()
    parts = _validate_confined_rel_parts(raw_path)
    try:
        resolved_root = allowed_dir.resolve(strict=True)
    except OSError as error:
        raise APIError(
            400,
            "configured --enable-mongrel-kv-dir is inaccessible",
            "mongrel_kv_security_error",
        ) from error
    try:
        dir_fd = os.open(str(resolved_root), root_dir_flags)
    except OSError as error:
        raise APIError(
            400,
            "configured --enable-mongrel-kv-dir cannot be opened",
            "mongrel_kv_security_error",
        ) from error
    try:
        st_root = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_root.st_mode):
            raise APIError(
                400,
                "configured --enable-mongrel-kv-dir is not a directory",
                "mongrel_kv_security_error",
            )
        for comp in parts[:-1]:
            try:
                next_fd = os.open(comp, step_dir_flags, dir_fd=dir_fd)
            except OSError as error:
                if error.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
                    raise APIError(
                        400,
                        f"refusing symlink or non-directory component in path: {raw_path!r}",
                        "mongrel_kv_security_error",
                    ) from error
                raise FileNotFoundError(raw_path) from error
            os.close(dir_fd)
            dir_fd = next_fd
        out_fd = dir_fd
        dir_fd = -1
        return out_fd, parts[-1]
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _read_confined_leaf(
    parent_fd: int, leaf: str, max_bytes: int, label: str, *, optional: bool
) -> bytes | None:
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None
        raise
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise APIError(
                400,
                f"refusing symlink or non-regular file: {label}",
                "mongrel_kv_security_error",
            ) from error
        raise APIError(
            400, f"failed to open MongrelKV file: {label}", "mongrel_kv_io_error"
        ) from error
    return _read_fd_bounded_regular(fd, max_bytes, label)


def _read_confined_across_allowed_dirs(
    allowed_dirs: tuple[Path, ...],
    rel_path: str,
    max_bytes: int,
) -> bytes:
    _validate_confined_rel_parts(rel_path)
    for root in allowed_dirs:
        try:
            parent_fd, leaf = _open_confined_parent_dirfd(root, rel_path)
        except FileNotFoundError:
            continue
        try:
            data = _read_confined_leaf(
                parent_fd, leaf, max_bytes, rel_path, optional=False
            )
            assert data is not None
            return data
        except FileNotFoundError:
            continue
        finally:
            os.close(parent_fd)
    raise APIError(
        400,
        f"MongrelKV file not found inside configured --enable-mongrel-kv-dir: {rel_path}",
        "mongrel_kv_security_error",
    )


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise APIError(
                400,
                f"duplicate JSON key in manifest: {key!r}",
                "mongrel_kv_security_error",
            )
        out[key] = val
    return out


def _reject_json_constant(const: str) -> Any:
    raise APIError(
        400,
        f"non-standard JSON constant {const!r} in manifest",
        "mongrel_kv_security_error",
    )


def _validate_base_fingerprint_dict(obj: Any, source: str, *, require_schema: bool) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise APIError(400, f"{source} must be a JSON object", "mongrel_kv_security_error")
    extra = sorted(set(obj.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
    if extra:
        raise APIError(
            400,
            f"{source} contains unknown field(s): {extra}",
            "mongrel_kv_security_error",
        )
    schema = obj.get("schema")
    if schema is None:
        if require_schema:
            raise APIError(
                400, f"{source} missing required schema field", "mongrel_kv_security_error"
            )
    elif not isinstance(schema, str) or schema not in _SUPPORTED_BASE_FP_SCHEMAS:
        raise APIError(
            400, f"unsupported {source} schema {schema!r}", "mongrel_kv_security_error"
        )
    if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
        if not isinstance(obj["is_oscar_rv_folded"], bool):
            raise APIError(
                400,
                f"{source}.is_oscar_rv_folded must be a strict JSON boolean",
                "mongrel_kv_security_error",
            )
    if obj.get("vo_basis_sha256") is not None:
        _normalize_hex64(
            obj["vo_basis_sha256"], f"{source}.vo_basis_sha256", "mongrel_kv_security_error"
        )
    if obj.get("rotation_sha256") is not None:
        _normalize_hex64(
            obj["rotation_sha256"], f"{source}.rotation_sha256", "mongrel_kv_security_error"
        )
    if obj.get("rotation_layers") is not None:
        rl = obj["rotation_layers"]
        if not isinstance(rl, list) or any(
            isinstance(x, bool) or not isinstance(x, int) for x in rl
        ):
            raise APIError(
                400,
                f"{source}.rotation_layers must be a list of integers",
                "mongrel_kv_security_error",
            )
    return obj


def _parse_strict_manifest_json(raw: bytes, label: str) -> dict[str, Any]:
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise APIError(
            400,
            f"{label} exceeds 4 MiB manifest ceiling",
            "mongrel_kv_security_error",
        )
    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_json_constant,
        )
    except APIError:
        raise
    except Exception as error:
        raise APIError(
            400, f"malformed manifest JSON ({label}): {error}", "invalid_mongrel_kv_page"
        ) from error
    if not isinstance(obj, dict):
        raise APIError(400, f"{label} must be a JSON object", "mongrel_kv_security_error")
    extra = sorted(set(obj.keys()) - _MANIFEST_ALLOWED_KEYS)
    if extra:
        raise APIError(
            400,
            f"manifest contains unknown / unsigned top-level field(s): {extra}",
            "mongrel_kv_security_error",
        )
    if "enable_thinking" in obj and obj["enable_thinking"] is not None:
        if obj["enable_thinking"] is not False:
            raise APIError(
                400,
                "manifest enable_thinking must be false or null",
                "mongrel_kv_security_error",
            )
    if "chunk_layout_unknown" in obj and obj["chunk_layout_unknown"] is not None:
        if not isinstance(obj["chunk_layout_unknown"], bool):
            raise APIError(
                400,
                "manifest chunk_layout_unknown must be a strict JSON boolean",
                "mongrel_kv_security_error",
            )
    if obj.get("base_fingerprint") is not None:
        _validate_base_fingerprint_dict(
            obj["base_fingerprint"], "manifest.base_fingerprint", require_schema=False
        )
    if obj.get("ordered_revisions") is not None:
        revs = obj["ordered_revisions"]
        if not isinstance(revs, list):
            raise APIError(
                400, "manifest ordered_revisions must be a list", "mongrel_kv_security_error"
            )
        for item in revs:
            if not isinstance(item, dict):
                raise APIError(
                    400,
                    "manifest ordered_revisions entries must be objects",
                    "mongrel_kv_security_error",
                )
            extra_r = sorted(set(item.keys()) - _ORDERED_REVISION_ALLOWED_KEYS)
            if extra_r:
                raise APIError(
                    400,
                    f"manifest ordered_revisions entry has unknown key(s): {extra_r}",
                    "mongrel_kv_security_error",
                )
    if obj.get("chunk_spans") is not None:
        spans = obj["chunk_spans"]
        if not isinstance(spans, list):
            raise APIError(
                400, "manifest chunk_spans must be a list", "mongrel_kv_security_error"
            )
        for item in spans:
            if not isinstance(item, dict):
                raise APIError(
                    400,
                    "manifest chunk_spans entries must be objects",
                    "mongrel_kv_security_error",
                )
            extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
            if extra_s:
                raise APIError(
                    400,
                    f"manifest chunk_spans entry has unknown key(s): {extra_s}",
                    "mongrel_kv_security_error",
                )
    return obj


def _normalize_hex64(value: Any, label: str, code: str = "invalid_mongrel_kv_request") -> str:
    if not isinstance(value, str) or not _HEX64.fullmatch(value):
        raise APIError(400, f"{label} must be a 64-character hexadecimal SHA-256", code)
    return value.lower()


@dataclass(frozen=True)
class MongrelKvConfig:
    """Server-wide MongrelKV security & runtime policy (disabled by default)."""

    allowed_dirs: tuple[Path, ...] = ()
    expected_base_fingerprint: str | None = None
    expected_is_oscar_rv_folded: bool | None = None
    expected_system_prompt_sha256: str | None = None
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    expected_prefix_token_sha256: str | None = None
    hmac_key_env: str | None = None
    hmac_key: bytes | None = None
    require_manifest: bool = False
    require_checksum: bool = False
    require_system_prompt_sha256: bool = False
    require_base_fingerprint: bool = False
    strict_bolt_geometry: bool = False
    kv_format: str = "int8"
    state_format: str = "fp32"
    max_pages_per_request: int = 16
    max_total_tokens: int = 1_048_576

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs)

    @property
    def manifest_required(self) -> bool:
        """Unified provenance predicate across all manifest/HMAC/fingerprint policy flags."""
        return (
            self.require_manifest
            or self.require_checksum
            or self.require_system_prompt_sha256
            or self.require_base_fingerprint
            or self.hmac_key is not None
            or self.expected_system_prompt_sha256 is not None
            or self.expected_base_fingerprint is not None
            or self.expected_is_oscar_rv_folded is not None
        )

    @classmethod
    def from_args(cls, args, *, model_root: Path | None = None) -> MongrelKvConfig:
        allowed_dirs = tuple(getattr(args, "enable_mongrel_kv_dir", ()) or ())
        hmac_key_env = getattr(args, "mongrel_kv_hmac_key_env", None)
        hmac_key: bytes | None = None
        if hmac_key_env is not None:
            raw_key = os.environ.get(hmac_key_env)
            if not raw_key:
                raise ValueError(
                    f"--mongrel-kv-hmac-key-env {hmac_key_env} is not set or empty"
                )
            hmac_key = raw_key.encode("utf-8")

        expected_fp = getattr(args, "mongrel_kv_expected_base_fingerprint", None)
        expected_oscar: bool | None = None

        if allowed_dirs and model_root is not None:
            fp_path = Path(model_root) / "mindfall_base_fingerprint.json"
            if fp_path.exists() or fp_path.is_symlink():
                mk = _load_canonical_sdk()
                try:
                    fp_doc = mk.read_base_fingerprint(Path(model_root))
                except mk.MongrelKVError as error:
                    raise ValueError(
                        f"failed to read model base fingerprint: {error}"
                    ) from error
                if fp_doc is not None:
                    try:
                        _validate_base_fingerprint_dict(
                            fp_doc, "mindfall_base_fingerprint.json", require_schema=True
                        )
                    except APIError as error:
                        raise ValueError(str(error)) from error
                    vo_sha = str(fp_doc["vo_basis_sha256"]).lower()
                    if expected_fp is not None and not hmac.compare_digest(
                        expected_fp.lower(), vo_sha
                    ):
                        raise ValueError(
                            "--mongrel-kv-expected-base-fingerprint disagrees with "
                            "model directory mindfall_base_fingerprint.json"
                        )
                    expected_fp = vo_sha
                    if "is_oscar_rv_folded" in fp_doc and fp_doc["is_oscar_rv_folded"] is not None:
                        if not isinstance(fp_doc["is_oscar_rv_folded"], bool):
                            raise ValueError(
                                "mindfall_base_fingerprint.json is_oscar_rv_folded must be a boolean"
                            )
                        expected_oscar = fp_doc["is_oscar_rv_folded"]

        return cls(
            allowed_dirs=allowed_dirs,
            expected_base_fingerprint=expected_fp,
            expected_is_oscar_rv_folded=expected_oscar,
            expected_system_prompt_sha256=getattr(
                args, "mongrel_kv_expected_system_prompt_sha256", None
            ),
            expected_model_fingerprint=getattr(
                args, "mongrel_kv_expected_model_fingerprint", None
            ),
            expected_tokenizer_fingerprint=getattr(
                args, "mongrel_kv_expected_tokenizer_fingerprint", None
            ),
            expected_adapter_fingerprint=getattr(
                args, "mongrel_kv_expected_adapter_fingerprint", None
            ),
            expected_prefix_token_sha256=getattr(
                args, "mongrel_kv_expected_prefix_token_sha256", None
            ),
            hmac_key_env=hmac_key_env,
            hmac_key=hmac_key,
            require_manifest=bool(getattr(args, "mongrel_kv_require_manifest", False)),
            require_checksum=bool(getattr(args, "mongrel_kv_require_checksum", False)),
            require_system_prompt_sha256=bool(
                getattr(args, "mongrel_kv_require_system_prompt_sha256", False)
            ),
            require_base_fingerprint=bool(
                getattr(args, "mongrel_kv_require_base_fingerprint", False)
            ),
            strict_bolt_geometry=bool(
                getattr(args, "mongrel_kv_strict_bolt_geometry", False)
            ),
            kv_format=getattr(args, "kv_format", "int8"),
            state_format=getattr(args, "state_format", "fp32"),
        )


@dataclass(frozen=True)
class PageSpec:
    path: str
    manifest_path: str | None = None
    raw_path: str | None = None
    pos_offset: int | None = None
    expected_crc32: int | None = None
    expected_sha256: str | None = None
    expected_system_prompt_sha256: str | None = None
    expected_base_fingerprint: str | None = None
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    expected_prefix_token_sha256: str | None = None
    tenant_id: str | None = None


@dataclass(frozen=True)
class ValidatedMkkvLayer:
    """Validated MKKV layer descriptor without eager FP32 tensor unpacking."""

    layer_id: int
    head_dim: int
    is_global: bool
    quant: Any


@dataclass(frozen=True)
class ValidatedMkkvPage:
    """Validated MKKV v1/v2 metadata view; call `.decode()` when FP32 tensors are needed."""

    version: int
    is_mixed_v2: bool
    scope: str
    page_quant: Any
    group_size: int
    n_kv_heads: int
    n_tokens: int
    layers: tuple[ValidatedMkkvLayer, ...]
    _raw_blob: bytes
    _strict_bolt_geometry: bool = False

    @property
    def magic(self) -> bytes:
        return b"MKKV"

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(layer.layer_id for layer in self.layers)

    @property
    def has_local_layers(self) -> bool:
        return any(not layer.is_global for layer in self.layers)

    def decode(self) -> Any:
        """Materialize full decoded FP32 `mongrelkv.MongrelKVPage` tensors on demand."""
        mk = _load_canonical_sdk()
        return mk.parse_mkkv(
            self._raw_blob, strict_bolt_geometry=self._strict_bolt_geometry
        )


@dataclass(frozen=True)
class PreparedMongrelKvPrefix:
    format: str
    total_tokens: int
    start_pos: int
    isolation_key: str
    cache_salt_u128: int
    page_sha256s: tuple[str, ...]
    unpopulated_swa_layers: tuple[int, ...] = ()
    decoded_pages: tuple[Any, ...] = ()
    bypass_prefix_cache: bool = True
    skip_disk_tier: bool = True

    def materialize_pages(self) -> tuple[Any, ...]:
        """Return full FP32 decoded page objects, unpacking lazy MKKV pages on demand."""
        return tuple(
            page.decode() if isinstance(page, ValidatedMkkvPage) else page
            for page in self.decoded_pages
        )


def _parse_single_spec(raw: Any, label: str) -> PageSpec:
    if isinstance(raw, str):
        if not raw.strip() or "\x00" in raw:
            raise APIError(
                400,
                f"{label} must be a non-empty relative path without NUL bytes",
                "invalid_mongrel_kv_request",
            )
        return PageSpec(path=raw)
    if not isinstance(raw, dict):
        raise APIError(
            400,
            f"{label} must be a relative path string or page specification object",
            "invalid_mongrel_kv_request",
        )
    unknown = sorted(set(raw.keys()) - _ALLOWED_SPEC_KEYS)
    if unknown:
        raise APIError(
            400,
            f"{label} contains unknown field {unknown[0]!r}",
            "invalid_mongrel_kv_request",
        )
    path = raw.get("path")
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise APIError(
            400,
            f"{label}.path must be a non-empty relative path string",
            "invalid_mongrel_kv_request",
        )

    def opt_path(name: str) -> str | None:
        val = raw.get(name)
        if val is None:
            return None
        if not isinstance(val, str) or not val.strip() or "\x00" in val:
            raise APIError(
                400,
                f"{label}.{name} must be a non-empty relative path string",
                "invalid_mongrel_kv_request",
            )
        return val

    def opt_hex64(name: str) -> str | None:
        val = raw.get(name)
        if val is None:
            return None
        return _normalize_hex64(val, f"{label}.{name}")

    pos_offset = raw.get("pos_offset")
    if pos_offset is not None:
        if (
            not isinstance(pos_offset, int)
            or isinstance(pos_offset, bool)
            or not (0 <= pos_offset <= 0xFFFFFFFF)
        ):
            raise APIError(
                400,
                f"{label}.pos_offset must be an unsigned 32-bit integer",
                "invalid_mongrel_kv_request",
            )

    expected_crc32 = raw.get("expected_crc32")
    if expected_crc32 is not None:
        if isinstance(expected_crc32, str):
            text = expected_crc32.strip().lower().removeprefix("0x")
            if not re.fullmatch(r"[0-9a-f]{1,8}", text):
                raise APIError(
                    400,
                    f"{label}.expected_crc32 must be a uint32 or 8-hex string",
                    "invalid_mongrel_kv_request",
                )
            expected_crc32 = int(text, 16)
        elif (
            not isinstance(expected_crc32, int)
            or isinstance(expected_crc32, bool)
            or not (0 <= expected_crc32 <= 0xFFFFFFFF)
        ):
            raise APIError(
                400,
                f"{label}.expected_crc32 must be an unsigned 32-bit integer",
                "invalid_mongrel_kv_request",
            )

    tenant_id = raw.get("tenant_id")
    if tenant_id is not None:
        if not isinstance(tenant_id, str) or not tenant_id.strip() or "\x00" in tenant_id:
            raise APIError(
                400,
                f"{label}.tenant_id must be a non-empty string",
                "invalid_mongrel_kv_request",
            )

    return PageSpec(
        path=path,
        manifest_path=opt_path("manifest_path"),
        raw_path=opt_path("raw_path"),
        pos_offset=pos_offset,
        expected_crc32=expected_crc32,
        expected_sha256=opt_hex64("expected_sha256"),
        expected_system_prompt_sha256=opt_hex64("expected_system_prompt_sha256"),
        expected_base_fingerprint=opt_hex64("expected_base_fingerprint"),
        expected_model_fingerprint=opt_hex64("expected_model_fingerprint"),
        expected_tokenizer_fingerprint=opt_hex64("expected_tokenizer_fingerprint"),
        expected_adapter_fingerprint=opt_hex64("expected_adapter_fingerprint"),
        expected_prefix_token_sha256=opt_hex64("expected_prefix_token_sha256"),
        tenant_id=tenant_id,
    )


def parse_page_specs(body: dict[str, Any], *, max_pages: int = 16) -> tuple[PageSpec, ...]:
    """Parse `mongrel_kv_page` or `mongrel_kv_pages` strictly and fail closed."""
    single = body.get("mongrel_kv_page")
    multi = body.get("mongrel_kv_pages")
    if single is not None and multi is not None:
        raise APIError(
            400,
            "mongrel_kv_page and mongrel_kv_pages are mutually exclusive",
            "invalid_mongrel_kv_request",
        )
    if single is not None:
        return (_parse_single_spec(single, "mongrel_kv_page"),)
    if not isinstance(multi, list) or not multi:
        raise APIError(
            400,
            "mongrel_kv_pages must be a non-empty array of page specifications",
            "invalid_mongrel_kv_request",
        )
    if len(multi) > max_pages:
        raise APIError(
            400,
            f"mongrel_kv_pages supports at most {max_pages} pages per request",
            "invalid_mongrel_kv_request",
        )
    specs = tuple(
        _parse_single_spec(item, f"mongrel_kv_pages[{idx}]")
        for idx, item in enumerate(multi)
    )
    tenants = {spec.tenant_id for spec in specs}
    if len(tenants) > 1:
        raise APIError(
            400,
            "composed mongrel_kv_pages must share an identical tenant_id",
            "mongrel_kv_security_error",
        )
    return specs


def extract_effective_system_prompt_sha256(body: dict[str, Any]) -> str:
    """Derive server-side SHA-256 of effective system/developer text; fail closed on non-text."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise APIError(
            400,
            "messages must be a list when using MongrelKV",
            "invalid_mongrel_kv_request",
        )
    chunks: list[str] = []
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise APIError(
                400,
                f"messages[{idx}] must be an object",
                "invalid_mongrel_kv_request",
            )
        role = msg.get("role")
        if role not in ("system", "developer"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for p_idx, part in enumerate(content):
                if (
                    not isinstance(part, dict)
                    or part.get("type") != "text"
                    or not isinstance(part.get("text"), str)
                ):
                    raise APIError(
                        400,
                        f"messages[{idx}].content[{p_idx}] in {role} message must be plain text "
                        "when using MongrelKV",
                        "invalid_mongrel_kv_request",
                    )
                chunks.append(part["text"])
        else:
            raise APIError(
                400,
                f"messages[{idx}].content in {role} message must be text when using MongrelKV",
                "invalid_mongrel_kv_request",
            )
    effective = "\n".join(chunks)
    return hashlib.sha256(effective.encode("utf-8")).hexdigest()


def reject_thinking_with_mongrel_kv(body: dict[str, Any]) -> None:
    """Fail closed if a MongrelKV request enables, preserves, or budgets thinking/reasoning."""
    enable_thinking = body.get("enable_thinking")
    if enable_thinking is not None and enable_thinking is not False:
        raise APIError(
            400,
            "enable_thinking must be false or omitted when using MongrelKV injection",
            "invalid_mongrel_kv_request",
        )
    preserve_thinking = body.get("preserve_thinking")
    if preserve_thinking is not None and preserve_thinking is not False:
        raise APIError(
            400,
            "preserve_thinking must be false or omitted when using MongrelKV injection",
            "invalid_mongrel_kv_request",
        )
    for budget_field in (
        "thinking_token_budget",
        "thinking_budget",
        "max_thinking_tokens",
        "reasoning_budget",
        "budget_tokens",
    ):
        budget = body.get(budget_field)
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int) or budget != 0:
                raise APIError(
                    400,
                    f"{budget_field} must be 0 or omitted when using MongrelKV injection",
                    "invalid_mongrel_kv_request",
                )
    for effort_field in ("reasoning_effort", "effort"):
        effort = body.get(effort_field)
        if effort is not None:
            if not isinstance(effort, str) or effort.strip().lower() not in ("none", "off"):
                raise APIError(
                    400,
                    f"{effort_field} other than 'none' cannot be combined with MongrelKV injection",
                    "invalid_mongrel_kv_request",
                )
    thinking_obj = body.get("thinking")
    if thinking_obj is not None:
        if (
            not isinstance(thinking_obj, dict)
            or str(thinking_obj.get("type") or "").strip().lower() != "disabled"
        ):
            raise APIError(
                400,
                "thinking must be disabled when using MongrelKV injection",
                "invalid_mongrel_kv_request",
            )
    reasoning_obj = body.get("reasoning")
    if reasoning_obj is not None:
        if not isinstance(reasoning_obj, dict):
            raise APIError(
                400,
                "reasoning must be an object when provided with MongrelKV injection",
                "invalid_mongrel_kv_request",
            )
        r_enabled = reasoning_obj.get("enabled")
        if r_enabled is not None and r_enabled is not False:
            raise APIError(
                400,
                "reasoning.enabled must be false when using MongrelKV injection",
                "invalid_mongrel_kv_request",
            )
        r_effort = reasoning_obj.get("effort")
        if r_effort is not None and (
            not isinstance(r_effort, str) or r_effort.strip().lower() not in ("none", "off")
        ):
            raise APIError(
                400,
                "reasoning.effort other than 'none' cannot be combined with MongrelKV injection",
                "invalid_mongrel_kv_request",
            )
    output_cfg = body.get("output_config")
    if isinstance(output_cfg, dict):
        o_effort = output_cfg.get("effort")
        if o_effort is not None and (
            not isinstance(o_effort, str) or o_effort.strip().lower() not in ("none", "off")
        ):
            raise APIError(
                400,
                "output_config.effort other than 'none' cannot be combined with MongrelKV injection",
                "invalid_mongrel_kv_request",
            )
    kwargs = body.get("chat_template_kwargs")
    if kwargs is not None:
        if not isinstance(kwargs, dict):
            raise APIError(
                400,
                "chat_template_kwargs must be an object",
                "invalid_mongrel_kv_request",
            )
        kw_think = kwargs.get("enable_thinking")
        if kw_think is not None and kw_think is not False:
            raise APIError(
                400,
                "chat_template_kwargs.enable_thinking must be false or omitted with MongrelKV",
                "invalid_mongrel_kv_request",
            )
        kw_effort = kwargs.get("reasoning_effort")
        if kw_effort is not None:
            if not isinstance(kw_effort, str) or kw_effort.strip().lower() not in (
                "none",
                "off",
            ):
                raise APIError(
                    400,
                    "chat_template_kwargs.reasoning_effort other than 'none' cannot be combined "
                    "with MongrelKV injection",
                    "invalid_mongrel_kv_request",
                )


def reject_multimodal_messages(body: dict[str, Any]) -> None:
    """Fail closed if any message carries images, video, PDFs, or non-text media parts."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for p_idx, part in enumerate(content):
                if not isinstance(part, dict) or part.get("type") != "text":
                    raise APIError(
                        400,
                        f"multimodal content at messages[{idx}].content[{p_idx}] cannot be "
                        "combined with MongrelKV injection",
                        "invalid_mongrel_kv_request",
                    )


def _map_sdk_error(mk, error: Exception) -> APIError:
    if isinstance(error, (mk.MongrelKVSecurityError, mk.MongrelKVIntegrityError)):
        return APIError(400, str(error), "mongrel_kv_security_error")
    if isinstance(error, mk.MongrelKVCompatibilityError):
        return APIError(400, str(error), "unsupported_mongrel_kv_architecture")
    if isinstance(error, mk.MongrelKVValidationError):
        return APIError(400, str(error), "invalid_mongrel_kv_page")
    return APIError(400, str(error), "invalid_mongrel_kv_page")


def _extract_mhsp_raw_index_tail(ring, n_pos: int, stride: int, idx_hd: int):
    eff_stride = max(int(stride), 1)
    rem = int(n_pos) % eff_stride
    base_pos = int(n_pos) - rem
    slots = [((base_pos + m) & 63) for m in range(rem)]
    return ring[slots, :idx_hd]


def _trailing_ple_token_history(
    tok_hist, ngram_size: int, eos_token_id: int = 248044
) -> list[int]:
    ctx_len = max(int(ngram_size) - 1, 0)
    if ctx_len == 0:
        return []
    vals = [int(x) for x in tok_hist]
    if len(vals) >= ctx_len:
        return vals[-ctx_len:]
    return [eos_token_id] * (ctx_len - len(vals)) + vals


def _compute_isolation_key(
    *,
    tenant_id: str | None,
    page_sha256s: tuple[str, ...],
    system_prompt_sha256: str | None,
    base_fingerprint: str | None,
    start_pos: int,
) -> tuple[str, int]:
    """Compute normative MongrelKV §5 isolation salt + matching 128-bit little-endian salt."""
    tenant = tenant_id or ""
    if not isinstance(tenant, str) or "\x00" in tenant:
        raise APIError(
            400,
            "isolation salt tenant_id must not contain NUL bytes",
            "mongrel_kv_security_error",
        )
    if (
        isinstance(start_pos, bool)
        or not isinstance(start_pos, int)
        or not (0 <= start_pos <= 0xFFFFFFFF)
    ):
        raise APIError(
            400,
            "isolation salt pos_offset must be an unsigned 32-bit integer",
            "invalid_mongrel_kv_page",
        )
    sys_raw = system_prompt_sha256 or ""
    if not isinstance(sys_raw, str) or "\x00" in sys_raw:
        raise APIError(
            400,
            "isolation salt system_prompt_sha256 must not contain NUL bytes",
            "mongrel_kv_security_error",
        )
    bfp_raw = base_fingerprint or ""
    if not isinstance(bfp_raw, str) or "\x00" in bfp_raw:
        raise APIError(
            400,
            "isolation salt base_fingerprint must not contain NUL bytes",
            "mongrel_kv_security_error",
        )

    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", start_pos))
    h.update(b"\x00")
    h.update(sys_raw.strip().lower().encode("utf-8"))
    h.update(b"\x00")
    h.update(bfp_raw.strip().lower().encode("utf-8"))
    for sha in page_sha256s:
        if not isinstance(sha, str) or "\x00" in sha:
            raise APIError(
                400,
                "isolation salt page_sha256 must not contain NUL bytes",
                "mongrel_kv_security_error",
            )
        h.update(b"\x00")
        h.update(sha.strip().lower().encode("utf-8"))
    digest = h.digest()
    iso_key = "mongrelkv:" + digest.hex()
    return iso_key, int.from_bytes(digest[:16], "little")


def _target_kind_for_family(family_name: str | None) -> str:
    if family_name in _MKKV_FAMILY_GEOMETRY:
        return "mkkv"
    if family_name in _MHSP_FAMILIES or (
        isinstance(family_name, str) and family_name.startswith("Qwen")
    ):
        return "mhsp"
    if family_name in _CHSP_FAMILIES:
        return "chsp"
    return "unsupported"


def _verify_hybrid_envelope_and_manifest(
    mk,
    config: MongrelKvConfig,
    spec: PageSpec,
    page: Any,
    manifest: dict[str, Any] | None,
) -> None:
    if manifest is not None and manifest.get("captured_token_origin") not in (None, 0):
        raise APIError(
            400,
            f"hybrid manifest captured_token_origin must be 0 or null, got "
            f"{manifest.get('captured_token_origin')!r}",
            "mongrel_kv_security_error",
        )
    env = page.envelope
    checks = (
        ("model_fingerprint", env.model_fingerprint.hex(), config.expected_model_fingerprint),
        ("model_fingerprint", env.model_fingerprint.hex(), spec.expected_model_fingerprint),
        (
            "tokenizer_fingerprint",
            env.tokenizer_fingerprint.hex(),
            config.expected_tokenizer_fingerprint,
        ),
        (
            "tokenizer_fingerprint",
            env.tokenizer_fingerprint.hex(),
            spec.expected_tokenizer_fingerprint,
        ),
        (
            "adapter_fingerprint",
            env.adapter_fingerprint.hex(),
            config.expected_adapter_fingerprint,
        ),
        (
            "adapter_fingerprint",
            env.adapter_fingerprint.hex(),
            spec.expected_adapter_fingerprint,
        ),
        (
            "prefix_token_sha256",
            env.prefix_token_sha256.hex(),
            config.expected_prefix_token_sha256,
        ),
        (
            "prefix_token_sha256",
            env.prefix_token_sha256.hex(),
            spec.expected_prefix_token_sha256,
        ),
    )
    for label, actual_hex, expected in checks:
        if expected is not None:
            want = _normalize_hex64(expected, f"expected_{label}", "mongrel_kv_security_error")
            if not hmac.compare_digest(actual_hex, want):
                raise APIError(
                    400,
                    f"hybrid envelope {label} mismatch",
                    "mongrel_kv_security_error",
                )
    if manifest is not None and manifest.get("prefix_token_sha256") is not None:
        want_pt = _normalize_hex64(
            manifest["prefix_token_sha256"],
            "manifest.prefix_token_sha256",
            "mongrel_kv_security_error",
        )
        if not hmac.compare_digest(env.prefix_token_sha256.hex(), want_pt):
            raise APIError(
                400,
                "hybrid manifest prefix_token_sha256 disagrees with envelope",
                "mongrel_kv_security_error",
            )
    if isinstance(page, mk.Qwen4StatePage) and env.n_pos > 0:
        tok_bytes = page.tok_hist.astype("<i4", copy=False).tobytes()
        if not hmac.compare_digest(
            hashlib.sha256(tok_bytes).hexdigest(), env.prefix_token_sha256.hex()
        ):
            raise APIError(
                400,
                "MHSP envelope prefix_token_sha256 disagrees with SHA256(le32(tok_hist))",
                "invalid_mongrel_kv_page",
            )


def _validate_mkkv_no_fp32_unpack(
    mk,
    raw_blob: bytes,
    *,
    strict_bolt_geometry: bool,
) -> ValidatedMkkvPage:
    """Validate MKKV v1/v2 headers, descriptors, bounds, and tensor invariants without FP32 decode."""
    np = importlib.import_module("numpy")

    n_bytes = len(raw_blob)
    resolve_blob = getattr(mk, "resolve_max_blob_bytes", None)
    max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk.MAX_MONGREL_KV_BLOB_BYTES)
    resolve_decoded = getattr(mk, "resolve_max_decoded_bytes", None)
    max_decoded = int(resolve_decoded()) if callable(resolve_decoded) else int(mk.MAX_DECODED_BYTES)
    if n_bytes > max_blob:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if n_bytes > hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {n_bytes} to override"
        )
        raise mk.MongrelKVValidationError(
            f"MKKV blob length {n_bytes} exceeds {max_blob} bytes ({hint})"
        )
    if n_bytes < mk.MKKV_HEADER_BYTES:
        raise mk.MongrelKVValidationError(
            f"MKKV blob truncated: {n_bytes} < {mk.MKKV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from("<4sHBBHHIHH", raw_blob, 0)
    if magic != mk.MKKV_MAGIC:
        raise mk.MongrelKVValidationError(
            f"MKKV magic mismatch: got {magic!r}, expected {mk.MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise mk.MongrelKVValidationError(
            f"Unsupported non-zero MKKV flags 0x{flags:04x}"
        )
    if scope_id not in mk.WIRE_ID_TO_SCOPE:
        raise mk.MongrelKVValidationError(f"Unknown MKKV scope_id {scope_id}")
    scope = mk.WIRE_ID_TO_SCOPE[scope_id]
    exp_layers = mk.SCOPE_LAYERS[scope]
    if n_layers != len(exp_layers):
        raise mk.MongrelKVValidationError(
            f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}"
        )
    if n_tokens == 0 or n_kv_heads == 0:
        raise mk.MongrelKVValidationError(
            f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )
    if strict_bolt_geometry and n_kv_heads != mk.BOLT_KV_HEADS:
        raise mk.MongrelKVValidationError(
            f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({mk.BOLT_KV_HEADS})"
        )

    if version == mk.MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = mk.KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise mk.MongrelKVValidationError(
                f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}"
            )
        desc_size = mk.MKKV_V1_LAYER_DESC_BYTES
    elif version == mk.MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = mk.KvQuantKind.BF16
        if quant_byte != mk.MKKV_QUANT_MIXED_V2:
            raise mk.MongrelKVValidationError(
                f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF"
            )
        if group_size != 0:
            raise mk.MongrelKVValidationError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
        desc_size = mk.MKKV_V2_LAYER_DESC_BYTES
    else:
        raise mk.MongrelKVValidationError(
            f"Unsupported MKKV version {version} (expected 1 or 2)"
        )

    mv = memoryview(raw_blob)
    pos = mk.MKKV_HEADER_BYTES
    total_decoded_bytes = 0
    layers: list[ValidatedMkkvLayer] = []
    bf16_chunk_elems = 65536
    bf16_scratch: Any = None

    def _validate_tensor_view(
        d_start: int, d_len: int, s_start: int, s_len: int, lq: Any
    ) -> None:
        nonlocal bf16_scratch
        if lq == mk.KvQuantKind.BF16:
            u16 = np.frombuffer(mv[d_start : d_start + d_len], dtype="<u2")
            if u16.size == 0:
                return
            if bf16_scratch is None:
                bf16_scratch = np.empty(bf16_chunk_elems, dtype=np.uint16)
            abs_mask = np.uint16(0x7FFF)
            for off in range(0, u16.size, bf16_chunk_elems):
                chunk = u16[off : off + bf16_chunk_elems]
                buf = bf16_scratch[: chunk.size]
                np.bitwise_and(chunk, abs_mask, out=buf)
                if int(buf.max()) >= 0x7F80:
                    raise mk.MongrelKVValidationError(
                        "MKKV BF16 tensor contains non-finite value"
                    )
            return

        scales_u16 = np.frombuffer(mv[s_start : s_start + s_len], dtype="<u2")
        if np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise mk.MongrelKVValidationError("MKKV scales contain non-finite FP16 value")
        if lq == mk.KvQuantKind.INT8_G32:
            if np.any((scales_u16 & np.uint16(0x8000)) != 0):
                raise mk.MongrelKVValidationError(
                    "MKKV int8_g32 contains negative FP16 scale"
                )
            if raw_blob.find(b"\x80", d_start, d_start + d_len) != -1:
                raise mk.MongrelKVValidationError(
                    "MKKV int8_g32 contains non-canonical quantized value -128"
                )
            zero_idx = np.flatnonzero(scales_u16 == 0)
            if zero_idx.size > 0:
                q_u8 = np.frombuffer(mv[d_start : d_start + d_len], dtype=np.uint8).reshape(
                    -1, 32
                )
                if np.any(q_u8[zero_idx] != 0):
                    raise mk.MongrelKVValidationError(
                        "MKKV int8_g32 has zero scale with non-zero quantized element"
                    )
            return
        if lq != mk.KvQuantKind.INT4_G32:
            raise mk.MongrelKVValidationError(f"Unsupported MKKV quant kind {lq!r}")

    for idx, exp_lid in enumerate(exp_layers):
        if pos + desc_size > n_bytes:
            raise mk.MongrelKVValidationError(
                f"MKKV truncated layer descriptor at index {idx}"
            )
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                "<HHBBIIII", raw_blob, pos
            )
            if is_glob_b > 1:
                raise mk.MongrelKVValidationError(
                    f"MKKV v1 invalid is_global byte {is_glob_b}"
                )
            if res != 0:
                raise mk.MongrelKVValidationError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}"
                )
            exp_glob = mk.is_global_layer(exp_lid)
            if (is_glob_b == 1) != exp_glob:
                raise mk.MongrelKVValidationError(
                    f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}"
                )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = (
                struct.unpack_from("<HHBBBBIIII", raw_blob, pos)
            )
            lq = mk.KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise mk.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}"
                )
            if res0 != 0 or res1 != 0:
                raise mk.MongrelKVValidationError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})"
                )
            exp_glob = mk.is_global_layer(exp_lid)
        pos += desc_size

        if lid != exp_lid:
            raise mk.MongrelKVValidationError(
                f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}"
            )
        if hd <= 0 or hd > mk.MAX_HEAD_DIM:
            raise mk.MongrelKVValidationError(
                f"Invalid MKKV head_dim {hd} (must be in 1..={mk.MAX_HEAD_DIM})"
            )
        if strict_bolt_geometry:
            exp_hd = mk.BOLT_GLOBAL_HEAD_DIM if exp_glob else mk.BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise mk.MongrelKVValidationError(
                    f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}"
                )
        n_el = n_tokens * n_kv_heads * hd
        if lq == mk.KvQuantKind.BF16:
            exp_data_len, exp_scales_len = n_el * 2, 0
        else:
            if hd % 32 != 0:
                raise mk.MongrelKVValidationError(
                    f"MKKV {lq.label} head_dim ({hd}) must be a multiple of 32"
                )
            exp_scales_len = (n_el // 32) * 2
            if lq == mk.KvQuantKind.INT8_G32:
                exp_data_len = n_el
            else:
                if n_el % 2 != 0:
                    raise mk.MongrelKVValidationError(
                        "MKKV int4_g32 element count must be even"
                    )
                exp_data_len = n_el // 2

        if k_len != exp_data_len or v_len != exp_data_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )
        need = k_len + v_len + ks_len + vs_len
        if pos + need > n_bytes:
            raise mk.MongrelKVValidationError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        total_decoded_bytes += n_el * 2 * 4
        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len

        layers.append((lid, hd, exp_glob, lq, k_start, k_len, v_start, v_len, ks_start, ks_len, vs_start, vs_len))

    if pos != n_bytes:
        raise mk.MongrelKVValidationError(
            f"MKKV trailing bytes after payload: {n_bytes - pos} unexpected byte(s)"
        )
    if total_decoded_bytes > max_decoded:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_decoded_bytes > hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded_bytes} to override"
        )
        raise mk.MongrelKVValidationError(
            f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded} bytes ({hint})"
        )
    validated_layers: list[ValidatedMkkvLayer] = []
    for lid, hd, exp_glob, lq, k_start, k_len, v_start, v_len, ks_start, ks_len, vs_start, vs_len in layers:
        _validate_tensor_view(k_start, k_len, ks_start, ks_len, lq)
        _validate_tensor_view(v_start, v_len, vs_start, vs_len, lq)
        validated_layers.append(
            ValidatedMkkvLayer(layer_id=lid, head_dim=hd, is_global=exp_glob, quant=lq)
        )
    layers = validated_layers

    return ValidatedMkkvPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
        _raw_blob=raw_blob,
        _strict_bolt_geometry=strict_bolt_geometry,
    )


def _verify_mkkv_manifest_cross_checks(
    mk, page: ValidatedMkkvPage, manifest: dict[str, Any]
) -> None:
    """Enforce the canonical MongrelKVPage manifest cross-checks on lazy ValidatedMkkvPage."""
    rep_k = manifest.get("representation_kind")
    if isinstance(rep_k, str) and rep_k and rep_k != "mongrel_kv":
        raise APIError(
            400,
            f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'",
            "mongrel_kv_security_error",
        )
    raw_ls = manifest.get("layer_set")
    if raw_ls is not None and raw_ls != []:
        if not isinstance(raw_ls, list) or any(
            isinstance(x, bool) or not isinstance(x, int) for x in raw_ls
        ):
            raise APIError(
                400,
                "MongrelKV manifest layer_set must be a list of integers",
                "mongrel_kv_security_error",
            )
        if tuple(raw_ls) != page.layer_ids:
            raise APIError(
                400,
                "MongrelKV manifest layer_set does not match binary payload",
                "mongrel_kv_security_error",
            )
    if page.is_mixed_v2:
        exp_quants, exp_dtype = ("mixed_v2",), "mixed_v2"
    elif page.page_quant == mk.KvQuantKind.BF16:
        exp_quants, exp_dtype = ("none", "bf16"), "bf16"
    elif page.page_quant == mk.KvQuantKind.INT8_G32:
        exp_quants, exp_dtype = ("int8_g32",), "int8"
    else:
        exp_quants, exp_dtype = ("int4_g32",), "int4"
    mq = manifest.get("quantization")
    if isinstance(mq, str) and mq and mq not in exp_quants:
        raise APIError(
            400,
            f"MongrelKV manifest quantization {mq!r} not in {exp_quants!r}",
            "mongrel_kv_security_error",
        )
    md = manifest.get("dtype")
    if isinstance(md, str) and md and md != exp_dtype:
        raise APIError(
            400,
            f"MongrelKV manifest dtype {md!r} != {exp_dtype!r}",
            "mongrel_kv_security_error",
        )
    raw_shape = manifest.get("shape")
    if raw_shape is not None and raw_shape != []:
        exp_shape = [len(page.layers), page.n_tokens, page.n_kv_heads]
        if (
            not isinstance(raw_shape, list)
            or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_shape)
            or raw_shape != exp_shape
        ):
            raise APIError(
                400,
                f"MongrelKV manifest shape {raw_shape!r} != {exp_shape!r}",
                "mongrel_kv_security_error",
            )


def _load_and_verify_single(
    mk,
    config: MongrelKvConfig,
    spec: PageSpec,
    effective_sys_sha: str,
    *,
    decode_tensors: bool = False,
):
    if spec.expected_system_prompt_sha256 is not None and not hmac.compare_digest(
        spec.expected_system_prompt_sha256, effective_sys_sha
    ):
        raise APIError(
            400,
            "request expected_system_prompt_sha256 disagrees with effective system prompt",
            "mongrel_kv_security_error",
        )

    # Descriptor-pinned single-read confined load (eliminates TOCTOU and handles symlinked roots).
    _validate_confined_rel_parts(spec.path)
    raw_blob: bytes | None = None
    manifest_bytes: bytes | None = None
    raw_sidecar_bytes: bytes | None = None
    manifest_label = ""
    for root in config.allowed_dirs:
        try:
            parent_fd, leaf = _open_confined_parent_dirfd(root, spec.path)
        except FileNotFoundError:
            continue
        try:
            resolve_blob = getattr(mk, "resolve_max_blob_bytes", None)
            max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk.MAX_MONGREL_KV_BLOB_BYTES)
            try:
                raw_blob = _read_confined_leaf(
                    parent_fd,
                    leaf,
                    max_blob,
                    spec.path,
                    optional=False,
                )
            except FileNotFoundError:
                continue
            stem = Path(leaf).stem
            if spec.manifest_path is None:
                manifest_bytes = _read_confined_leaf(
                    parent_fd,
                    f"{stem}.manifest.json",
                    _MAX_MANIFEST_BYTES,
                    f"{stem}.manifest.json",
                    optional=True,
                )
                manifest_label = f"{stem}.manifest.json"
                if manifest_bytes is None:
                    manifest_bytes = _read_confined_leaf(
                        parent_fd,
                        f"{leaf}.manifest.json",
                        _MAX_MANIFEST_BYTES,
                        f"{leaf}.manifest.json",
                        optional=True,
                    )
                    manifest_label = f"{leaf}.manifest.json"
            if spec.raw_path is None:
                raw_sidecar_bytes = _read_confined_leaf(
                    parent_fd,
                    f"{stem}.raw",
                    max_blob,
                    f"{stem}.raw",
                    optional=True,
                )
            break
        finally:
            os.close(parent_fd)

    if raw_blob is None:
        raise APIError(
            400,
            f"MongrelKV page not found inside configured --enable-mongrel-kv-dir: {spec.path}",
            "mongrel_kv_security_error",
        )

    if spec.manifest_path is not None:
        manifest_bytes = _read_confined_across_allowed_dirs(
            config.allowed_dirs, spec.manifest_path, _MAX_MANIFEST_BYTES
        )
        manifest_label = spec.manifest_path

    if spec.raw_path is not None:
        resolve_blob = getattr(mk, "resolve_max_blob_bytes", None)
        max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk.MAX_MONGREL_KV_BLOB_BYTES)
        raw_sidecar_bytes = _read_confined_across_allowed_dirs(
            config.allowed_dirs, spec.raw_path, max_blob
        )

    manifest: dict[str, Any] | None = None
    if manifest_bytes is not None:
        manifest = _parse_strict_manifest_json(manifest_bytes, manifest_label)

    try:
        if not decode_tensors and len(raw_blob) >= 4 and raw_blob[:4] == mk.MKKV_MAGIC:
            page: Any = _validate_mkkv_no_fp32_unpack(
                mk, raw_blob, strict_bolt_geometry=config.strict_bolt_geometry
            )
        else:
            page = mk.parse_mongrelkv_page(
                raw_blob, strict_bolt_geometry=config.strict_bolt_geometry
            )
    except mk.MongrelKVError as error:
        raise _map_sdk_error(mk, error) from error

    need_manifest = (
        config.manifest_required
        or spec.expected_system_prompt_sha256 is not None
        or spec.expected_base_fingerprint is not None
    )
    if need_manifest and manifest is None:
        raise APIError(
            400,
            "MongrelKV security policy requires a verified .manifest.json sidecar",
            "mongrel_kv_security_error",
        )

    eff_expected_fp = config.expected_base_fingerprint or spec.expected_base_fingerprint
    eff_expected_sys = (
        config.expected_system_prompt_sha256 or spec.expected_system_prompt_sha256
    )

    try:
        blob_sha256, blob_crc32 = mk.verify_page_security(
            raw_blob,
            page,
            manifest=manifest,
            raw_sidecar_bytes=raw_sidecar_bytes,
            expected_crc32=spec.expected_crc32,
            expected_sha256=spec.expected_sha256,
            expected_system_prompt_sha256=eff_expected_sys,
            expected_base_fingerprint=eff_expected_fp,
            hmac_key=config.hmac_key,
        )
    except mk.MongrelKVError as error:
        raise _map_sdk_error(mk, error) from error

    if manifest is not None and isinstance(page, ValidatedMkkvPage):
        _verify_mkkv_manifest_cross_checks(mk, page, manifest)

    if manifest is not None:
        has_ch = isinstance(manifest.get("content_hash"), str) and bool(
            manifest["content_hash"].strip()
        )
        has_chk = isinstance(manifest.get("checksum"), str) and bool(
            manifest["checksum"].strip()
        )
        # Mandatory page-digest binding whenever HMAC authentication or require_checksum is enabled.
        if (config.hmac_key is not None or config.require_checksum) and (
            not has_ch or not has_chk
        ):
            raise APIError(
                400,
                "authenticated or checksum-required manifest must bind non-empty "
                "content_hash and checksum",
                "mongrel_kv_security_error",
            )
        manifest_sys = manifest.get("system_prompt_sha256")
        if config.require_system_prompt_sha256 and not manifest_sys:
            raise APIError(
                400,
                "manifest missing required system_prompt_sha256",
                "mongrel_kv_security_error",
            )
        if manifest_sys:
            norm_msys = _normalize_hex64(
                manifest_sys, "manifest system_prompt_sha256", "mongrel_kv_security_error"
            )
            if not hmac.compare_digest(norm_msys, effective_sys_sha):
                raise APIError(
                    400,
                    "effective request system_prompt_sha256 disagrees with manifest",
                    "mongrel_kv_security_error",
                )
        base_fp = manifest.get("base_fingerprint")
        has_fp = isinstance(base_fp, dict) and bool(base_fp.get("vo_basis_sha256"))
        if config.require_base_fingerprint and not has_fp:
            raise APIError(
                400,
                "manifest missing required base_fingerprint.vo_basis_sha256",
                "mongrel_kv_security_error",
            )
        if config.expected_is_oscar_rv_folded is not None:
            if not isinstance(base_fp, dict) or "is_oscar_rv_folded" not in base_fp:
                raise APIError(
                    400,
                    "manifest missing required base_fingerprint.is_oscar_rv_folded",
                    "mongrel_kv_security_error",
                )
            folded_val = base_fp["is_oscar_rv_folded"]
            if not isinstance(folded_val, bool):
                raise APIError(
                    400,
                    "manifest base_fingerprint.is_oscar_rv_folded must be a strict boolean",
                    "mongrel_kv_security_error",
                )
            if folded_val is not config.expected_is_oscar_rv_folded:
                raise APIError(
                    400,
                    "manifest base_fingerprint.is_oscar_rv_folded disagrees with loaded model",
                    "mongrel_kv_security_error",
                )
        if config.expected_base_fingerprint is not None:
            if not has_fp:
                raise APIError(
                    400,
                    "manifest missing required base_fingerprint.vo_basis_sha256",
                    "mongrel_kv_security_error",
                )
            m_vo = _normalize_hex64(
                base_fp["vo_basis_sha256"],
                "manifest base_fingerprint.vo_basis_sha256",
                "mongrel_kv_security_error",
            )
            want_cfg_fp = _normalize_hex64(
                config.expected_base_fingerprint,
                "config expected_base_fingerprint",
                "mongrel_kv_security_error",
            )
            if not hmac.compare_digest(m_vo, want_cfg_fp):
                raise APIError(
                    400,
                    "server expected_base_fingerprint disagrees with manifest",
                    "mongrel_kv_security_error",
                )
        if spec.expected_base_fingerprint is not None:
            if not has_fp:
                raise APIError(
                    400,
                    "manifest missing required base_fingerprint.vo_basis_sha256",
                    "mongrel_kv_security_error",
                )
            m_vo = _normalize_hex64(
                base_fp["vo_basis_sha256"],
                "manifest base_fingerprint.vo_basis_sha256",
                "mongrel_kv_security_error",
            )
            if not hmac.compare_digest(m_vo, spec.expected_base_fingerprint):
                raise APIError(
                    400,
                    "request expected_base_fingerprint disagrees with manifest",
                    "mongrel_kv_security_error",
                )

    if isinstance(page, (mk.Qwen4StatePage, mk.CascadeStatePage)):
        _verify_hybrid_envelope_and_manifest(mk, config, spec, page, manifest)

    return mk.LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(raw_blob),
        manifest=manifest,
        source_path=None,
    )


def prepare_mongrel_kv_prefix(
    config: MongrelKvConfig,
    body: dict[str, Any],
    *,
    family_name: str | None,
    max_context_tokens: int,
    decode_tensors: bool = False,
) -> PreparedMongrelKvPrefix | None:
    """Validate, verify, and prepare opt-in MongrelKV page(s) for a Chat/Messages/Responses job.

    When `decode_tensors` is False (default validation/forwarding path), MKKV pages are validated
    without unpacking layer tensors to FP32; pass `decode_tensors=True` (or call
    `PreparedMongrelKvPrefix.materialize_pages()`) when full decoded FP32 tensors are required.
    """
    if not has_mongrel_kv_fields(body):
        return None
    if not config.enabled:
        raise APIError(
            400,
            "MongrelKV page loading is disabled; restart Splash with --enable-mongrel-kv-dir",
            "mongrel_kv_disabled",
        )

    reject_thinking_with_mongrel_kv(body)
    reject_multimodal_messages(body)
    specs = parse_page_specs(body, max_pages=config.max_pages_per_request)
    effective_sys_sha = extract_effective_system_prompt_sha256(body)
    mk = _load_canonical_sdk()

    loaded_pages = [
        _load_and_verify_single(
            mk, config, spec, effective_sys_sha, decode_tensors=decode_tensors
        )
        for spec in specs
    ]

    first_page = loaded_pages[0].page
    target_kind = _target_kind_for_family(family_name)

    mkkv_types = (mk.MongrelKVPage, ValidatedMkkvPage)
    if isinstance(first_page, mkkv_types):
        if any(not isinstance(item.page, mkkv_types) for item in loaded_pages):
            raise APIError(
                400,
                "cannot mix non-MKKV pages inside mongrel_kv_pages",
                "invalid_mongrel_kv_request",
            )
        if target_kind != "mkkv" or family_name not in _MKKV_FAMILY_GEOMETRY:
            raise APIError(
                400,
                f"MKKV sparse KV pages are unsupported on Splash model family {family_name!r}",
                "unsupported_mongrel_kv_architecture",
            )
        if config.kv_format not in _SUPPORTED_KV_FORMATS:
            raise APIError(
                400,
                f"MongrelKV requires --kv-format int8 or bf16, not {config.kv_format!r}",
                "unsupported_mongrel_kv_runtime",
            )

        geom = _MKKV_FAMILY_GEOMETRY[family_name]
        start_pos = specs[0].pos_offset if specs[0].pos_offset is not None else 0
        cursor = start_pos
        total_tokens = 0
        common_scope = first_page.scope
        common_heads = first_page.n_kv_heads
        for idx, (spec, loaded) in enumerate(zip(specs, loaded_pages, strict=True)):
            pg = loaded.page
            if pg.n_kv_heads != geom.n_kv_heads:
                raise APIError(
                    400,
                    f"MKKV n_kv_heads ({pg.n_kv_heads}) does not match {family_name} "
                    f"({geom.n_kv_heads})",
                    "unsupported_mongrel_kv_architecture",
                )
            for layer in pg.layers:
                if not (0 <= layer.layer_id < geom.num_layers):
                    raise APIError(
                        400,
                        f"MKKV layer_id {layer.layer_id} out of range for {family_name} "
                        f"({geom.num_layers} layers)",
                        "unsupported_mongrel_kv_architecture",
                    )
                target_is_global = layer.layer_id in geom.global_layers
                if bool(layer.is_global) != target_is_global:
                    raise APIError(
                        400,
                        f"MKKV layer {layer.layer_id} is_global={layer.is_global} disagrees "
                        f"with {family_name} schedule",
                        "unsupported_mongrel_kv_architecture",
                    )
                expected_hd = (
                    geom.global_head_dim if target_is_global else geom.local_head_dim
                )
                if layer.head_dim != expected_hd:
                    raise APIError(
                        400,
                        f"MKKV layer {layer.layer_id} head_dim={layer.head_dim} disagrees "
                        f"with {family_name} expected {expected_hd}",
                        "unsupported_mongrel_kv_architecture",
                    )

            if idx == 0:
                pos_off = start_pos
            else:
                if spec.pos_offset is not None and spec.pos_offset != cursor:
                    raise APIError(
                        400,
                        "composed MKKV page pos_offset must equal contiguous cursor",
                        "invalid_mongrel_kv_page",
                    )
                pos_off = cursor
                if pg.scope != common_scope or pg.n_kv_heads != common_heads:
                    raise APIError(
                        400,
                        "composed MKKV pages must share identical scope and n_kv_heads",
                        "invalid_mongrel_kv_page",
                    )

            p_orig = 0
            if loaded.manifest and loaded.manifest.get("captured_token_origin") is not None:
                raw_orig = loaded.manifest["captured_token_origin"]
                if (
                    not isinstance(raw_orig, int)
                    or isinstance(raw_orig, bool)
                    or raw_orig < 0
                ):
                    raise APIError(
                        400,
                        "manifest captured_token_origin must be a non-negative integer",
                        "invalid_mongrel_kv_page",
                    )
                p_orig = raw_orig
            delta_pos = pos_off - p_orig
            if delta_pos != 0 and any(not layer.is_global for layer in pg.layers):
                raise APIError(
                    400,
                    "MKKV local SWA layer cannot be RoPE-rebased with non-zero delta_pos",
                    "invalid_mongrel_kv_page",
                )
            cursor += pg.n_tokens
            total_tokens += pg.n_tokens
            if cursor > min(max_context_tokens, config.max_total_tokens):
                raise APIError(
                    400,
                    "MKKV composed end position exceeds server context window",
                    "invalid_mongrel_kv_page",
                )

        agg_expanded_bytes = sum(
            2 * total_tokens * common_heads * layer.head_dim * 4
            for layer in first_page.layers
        )
        resolve_decoded = getattr(mk, "resolve_max_decoded_bytes", None)
        max_decoded = int(resolve_decoded()) if callable(resolve_decoded) else int(mk.MAX_DECODED_BYTES)
        if agg_expanded_bytes > max_decoded:
            hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
            hint = (
                f"exceeds hard maximum {hard_max} bytes"
                if agg_expanded_bytes > hard_max
                else f"set MONGRELKV_MAX_DECODED_BYTES to at least {agg_expanded_bytes} to override"
            )
            raise APIError(
                400,
                f"composed MKKV expanded FP32 K+V bytes ({agg_expanded_bytes}) exceed {max_decoded}-byte ceiling ({hint})",
                "invalid_mongrel_kv_page",
            )

        populated_ids = {layer.layer_id for layer in first_page.layers}
        unpop_swa = tuple(
            lid
            for lid in range(geom.num_layers)
            if lid not in geom.global_layers and lid not in populated_ids
        )
        page_shas = tuple(item.sha256 for item in loaded_pages)
        eff_fp = config.expected_base_fingerprint or specs[0].expected_base_fingerprint
        if eff_fp is None:
            eff_fp = loaded_pages[0].base_fingerprint
        iso_key, salt_u128 = _compute_isolation_key(
            tenant_id=specs[0].tenant_id,
            page_sha256s=page_shas,
            system_prompt_sha256=effective_sys_sha,
            base_fingerprint=eff_fp,
            start_pos=start_pos,
        )
        return PreparedMongrelKvPrefix(
            format="MKKV",
            total_tokens=total_tokens,
            start_pos=start_pos,
            isolation_key=iso_key,
            cache_salt_u128=salt_u128,
            page_sha256s=page_shas,
            unpopulated_swa_layers=unpop_swa,
            decoded_pages=tuple(item.page for item in loaded_pages),
        )

    if isinstance(first_page, mk.Qwen4StatePage):
        if len(specs) > 1:
            raise APIError(
                400,
                "MHSP hybrid-state pages cannot be composed in mongrel_kv_pages",
                "invalid_mongrel_kv_request",
            )
        if specs[0].pos_offset not in (None, 0):
            raise APIError(
                400,
                "MHSP hybrid-state pages require pos_offset == 0",
                "invalid_mongrel_kv_page",
            )
        if target_kind != "mhsp":
            raise APIError(
                400,
                f"MHSP Qwen4 pages are unsupported on Splash model family {family_name!r}",
                "unsupported_mongrel_kv_architecture",
            )
        if config.kv_format not in _SUPPORTED_KV_FORMATS:
            raise APIError(
                400,
                f"MHSP requires --kv-format int8 or bf16, not {config.kv_format!r}",
                "unsupported_mongrel_kv_runtime",
            )
        if config.state_format != "fp32":
            raise APIError(
                400,
                "MHSP FP32 recurrent-state restoration requires --state-format fp32",
                "unsupported_mongrel_kv_runtime",
            )
        n_pos = first_page.envelope.n_pos
        if n_pos > min(max_context_tokens, config.max_total_tokens):
            raise APIError(
                400,
                "MHSP n_pos exceeds server context window",
                "invalid_mongrel_kv_page",
            )
        for layer in first_page.layers:
            if layer.row.layer_type == mk.MHSP_LAYER_TYPE_QSA:
                if layer.k_bytes is None or layer.v_bytes is None:
                    raise APIError(
                        400,
                        "MHSP QSA layer missing required K/V state",
                        "invalid_mongrel_kv_page",
                    )
                if (n_pos > 0 or layer.row.n_pool > 0) and layer.indexer is None:
                    raise APIError(
                        400,
                        "MHSP QSA layer missing required indexer ring state",
                        "invalid_mongrel_kv_page",
                    )
                if layer.indexer is not None:
                    _extract_mhsp_raw_index_tail(
                        layer.indexer.ring,
                        n_pos,
                        layer.row.pool_stride,
                        first_page.header.idx_hd,
                    )
            elif layer.row.layer_type == mk.MHSP_LAYER_TYPE_GDN:
                if n_pos > 0 and (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or layer.gdn.state is None
                ):
                    raise APIError(
                        400,
                        "MHSP GDN layer missing required conv_state or recurrent_state",
                        "invalid_mongrel_kv_page",
                    )
        _trailing_ple_token_history(first_page.tok_hist, first_page.header.ple_ngram)
        page_shas = (loaded_pages[0].sha256,)
        eff_fp = (
            config.expected_base_fingerprint
            or specs[0].expected_base_fingerprint
            or loaded_pages[0].base_fingerprint
        )
        iso_key, salt_u128 = _compute_isolation_key(
            tenant_id=specs[0].tenant_id,
            page_sha256s=page_shas,
            system_prompt_sha256=effective_sys_sha,
            base_fingerprint=eff_fp,
            start_pos=0,
        )
        return PreparedMongrelKvPrefix(
            format="MHSP",
            total_tokens=n_pos,
            start_pos=0,
            isolation_key=iso_key,
            cache_salt_u128=salt_u128,
            page_sha256s=page_shas,
            decoded_pages=(first_page,),
        )

    if isinstance(first_page, mk.CascadeStatePage):
        if len(specs) > 1:
            raise APIError(
                400,
                "CHSP Cascade 3 pages cannot be composed in mongrel_kv_pages",
                "invalid_mongrel_kv_request",
            )
        if specs[0].pos_offset not in (None, 0):
            raise APIError(
                400,
                "CHSP Cascade 3 pages require pos_offset == 0",
                "invalid_mongrel_kv_page",
            )
        if target_kind != "chsp":
            raise APIError(
                400,
                f"CHSP Cascade 3 pages are unsupported on Splash model family {family_name!r}",
                "unsupported_mongrel_kv_architecture",
            )
        if config.kv_format not in _SUPPORTED_KV_FORMATS:
            raise APIError(
                400,
                f"CHSP requires --kv-format int8 or bf16, not {config.kv_format!r}",
                "unsupported_mongrel_kv_runtime",
            )
        n_pos = first_page.envelope.n_pos
        if n_pos > min(max_context_tokens, config.max_total_tokens):
            raise APIError(
                400,
                "CHSP n_pos exceeds server context window",
                "invalid_mongrel_kv_page",
            )
        page_shas = (loaded_pages[0].sha256,)
        eff_fp = (
            config.expected_base_fingerprint
            or specs[0].expected_base_fingerprint
            or loaded_pages[0].base_fingerprint
        )
        iso_key, salt_u128 = _compute_isolation_key(
            tenant_id=specs[0].tenant_id,
            page_sha256s=page_shas,
            system_prompt_sha256=effective_sys_sha,
            base_fingerprint=eff_fp,
            start_pos=0,
        )
        return PreparedMongrelKvPrefix(
            format="CHSP",
            total_tokens=n_pos,
            start_pos=0,
            isolation_key=iso_key,
            cache_salt_u128=salt_u128,
            page_sha256s=page_shas,
            decoded_pages=(first_page,),
        )

    raise APIError(400, "unrecognized MongrelKV page type", "invalid_mongrel_kv_page")
