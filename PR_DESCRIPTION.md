# Add Opt-In MongrelKV v1/v2 Sparse KV & Hybrid Recurrent-State Integration

## Summary

Adds clean, opt-in **MongrelKV** (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2) support to Splash with zero duplicated binary wire codec code, strict fail-closed security confinement, prefix-cache and SSD-tier isolation, and DFlash2 speculative-decoding rollback floor protection.

All binary parsing, dequantization, FP64 RoPE rebasing, CRC32/SHA-256/HMAC-SHA256 verification, and POSIX path confinement are delegated directly to the canonical [MongrelKV](https://github.com/VisorCraft/MongrelKV) open-standard C11 single-header library (`mongrelkv.h`, consumed via `MONGRELKV_INCLUDE_DIR`) and canonical `mongrelkv` Python package (imported lazily only when MongrelKV is actively used).

When `--enable-mongrel-kv-dir` is omitted (the default), Splash's behavior, latency, launcher stdlib-only import footprint, and prefix-cache/SSD paths are completely unchanged, and any HTTP request carrying `mongrel_kv_page` or `mongrel_kv_pages` fails closed with HTTP `400` (`mongrel_kv_disabled`) without touching disk.

## Architecture

### 1. Native C++20 Runtime Layer (`runtime/` & `runtime/engine/`)
- **`runtime/MongrelKvCodec.hpp` / `runtime/MongrelKvCodec.cpp`** (Splash `shared` layer, `namespace splash::mongrelkv`):
  - Direct consumption of canonical `mongrelkv.h` (`#define MONGRELKV_IMPLEMENTATION` in `MongrelKvCodec.cpp`).
  - Confined multi-directory file loading (`mk_read_file_confined`, `O_NOFOLLOW | O_NONBLOCK`, rejecting `..`, outside absolute paths, leaf and intermediate symlinks, symlinked manifests, embedded NUL bytes, and named pipes/FIFOs).
  - Full security & provenance verification: CRC32, SHA-256, `4 MiB` manifest ceiling, strict closed-schema JSON parsing rejecting duplicate keys (including Unicode-escaped equivalents) and unsigned top-level aliases, unified manifest requirement predicate across all provenance/HMAC flags, canonical manifest HMAC-SHA256 verification (including pretty-printed and reordered manifests), mandatory page-digest binding (`content_hash` and combined `.raw || page` `checksum` required whenever HMAC or `requireChecksum` is active), `enable_thinking: false` enforcement, `system_prompt_sha256`, `base_fingerprint` (`mindfall.base_vo_fingerprint.v1` / `v2` `vo_basis_sha256` & strict boolean `is_oscar_rv_folded`), automatic `<model_root>/mindfall_base_fingerprint.json` loading, hybrid `captured_token_origin` (`0`/absent only), all 4 hybrid envelope 32-byte digests in constant time, and `MHSP` `SHA256(le32(tok_hist)) == envelope.prefix_token_sha256` verification.
  - **`MKKV` v1/v2 sparse global-only hydration:** Supports `fa_5_11_17_23` (Bolt E4B `head_dim=512`, `globalRopeDim=128` preserving all 384 unrotated dims bit-exact; Muse Glimmer 52-layer `head_dim=128` schedule) and `fa_plus_22`, `bf16` / canonical `int8_g32` / `int4_g32` / mixed `l23q8_restq4`, manifest `captured_token_origin` (`P_orig`) `delta_pos = pos_offset - P_orig` FP64 RoPE rebasing, local SWA layer `delta_pos != 0` rejection, post-RoPE K-norm rejection, contiguous multi-page composition, cross-tenant rejection, and per-family unpopulated SWA layer tracking.
  - **`MHSP` v1/v2 Qwen hybrid-state hydration (`3.22x` disk-quant FP32 restore):** Full Qwen4 / Qwen3.8-Flash-Next geometry validation, circular 64-entry `indexer_ring` tail extraction (`(n_pos - rem + m) & 63`), exact `ple_ngram - 1` `ple_token_history` window with EOS left-padding, fail-closed partial-presence GDN/QSA layer checks, and checked FP16/BF16 activation narrowing (`narrowF32Checked`).
  - **`CHSP` v1/v2 Cascade 3 hybrid-state hydration (`3.42x` disk-quant FP32 restore):** Full Mamba-2 + pure-NoPE (`rope_dim == 0`) decode, `ssm_inner_size`/`layer_pattern`/`position_contract` validation, and fail-closed `UnsupportedArchitecture` enforcement on every non-Cascade-3 Splash model family (validating wire integrity first so corrupt blobs always report `Validation`).
  - Normative MongrelKV §5 cross-language binary-transcript prefix isolation salt (`mongrelkv:<sha256>` + identical little-endian 128-bit `CacheSalt` across C++ and Python, rejecting embedded NUL bytes), `escapeStandardCacheSalt` anti-spoofing helper, and RAII volatile zero-scrubbing on teardown.
- **`runtime/engine/MongrelKv.hpp` / `runtime/engine/MongrelKv.cpp`** (Splash `engine` layer, `namespace splash::engine`):
  - **`MongrelKvPrefixGuard`:** Enforces DFlash2 speculative decoding boundaries — `planSuffixDraftContext` plans `DraftContextPlan` strictly past `injectedPrefixTokens` (`replayBegin = injectedPrefixTokens`, `restoresDraftState = false`, clean draft ring reset), `clampRollbackPosition` clamps every speculative rewind into `[injectedPrefixTokens, committedTokens]`, and `checkMutablePosition` fails closed on writes inside `[0, injectedPrefixTokens)`.
  - **`SplashMongrelKvPool`:** Atomic two-phase staging pool mirroring Splash's `PagedKv` (`Component::Base` + `Component::Window` with `kv::kAbsentPage` on untouched SWA layers) and GDN/Mamba recurrent states, coupled to `MongrelKvPrefixGuard` and volatile zero-scrubbing.
- **Engine & CLI Integration (`runtime/engine/Types.hpp`, `runtime/engine/Engine.cpp`, `runtime/engine/RuntimeResources.hpp`, `runtime/engine/NativeArguments.cpp`, `Makefile`, `dev/native.mk`):**
  - `EngineRequest::bypassPrefixCache` & `EngineRequest::mongrelKvPrefixTokens` cleanly bypass `Cache` / `KvCache` / `StateCache` / SSD `KvPageTier` lookup, admission, shared prefill boundary, and reply/block publication whenever set (zero overhead when `false`).
  - CLI parsing for `--enable-mongrel-kv-dir` (repeatable) and `--mongrel-kv-*` policy flags in `NativeArguments.cpp`, with fail-closed policy-without-dir rejection and golden command-line agreement in `dev/tests/engine/native_command_golden.txt` and `dev/tests/engine/native_arguments_test.cpp`.
  - Respects Splash's strict backend architecture rules (`runtime/engine` line budget and layer graph verified with `dev/tools/check_architecture.py`).

### 2. Python HTTP Server & Dialect Layer (`server/`)
- **`server/serve_options.py`:** Adds `--enable-mongrel-kv-dir` (repeatable) and all 8 `--mongrel-kv-*` security policy flags, fails closed when any policy flag is passed without `--enable-mongrel-kv-dir`, updates `engine_argv()` to forward repeatable engine flags, and keeps the launcher strictly Python standard-library-only.
- **`server/request_fields.py`:** Adds `MONGREL_KV_REQUEST_FIELDS` (kept separate from `CHAT_GENERATION_FIELDS` to preserve existing dialect contracts) and escapes `"mongrelkv:"` prefixes in client `cache_salt` values (`escape_standard_cache_salt`) to prevent namespace spoofing.
- **`server/mongrelkv.py`:** Lazily consumes the canonical `mongrelkv` Python library. Implements `MongrelKvConfig` (including `<model_root>/mindfall_base_fingerprint.json` auto-loading and HMAC env var validation), descriptor-pinned single-read `openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)` loading with canonicalized symlink-safe `--enable-mongrel-kv-dir` roots and atomic `raw_path` support (zero TOCTOU), strict closed-schema & duplicate-key JSON manifest parsing (`4 MiB` cap), mandatory page-digest binding on HMAC / `require_checksum`, hybrid `captured_token_origin` (`0`/absent) & 4-digest envelope verification, complete thinking/reasoning rejection (`enable_thinking`, `chat_template_kwargs`, `reasoning_effort`, `preserve_thinking`, `thinking_token_budget`, plus server-level `reasoning_effort` & `rendered.thinking` checks in `server/frontend.py`), per-family MKKV geometry validation (`Bolt-E4B` 24L vs `Muse-Glimmer-1.5-30B` 52L), and exact normative §5 128-bit `cache_salt` parity with C++.
- **`server/dialects/anthropic.py`, `server/dialects/responses.py`, `server/frontend.py`, `server/backend.py`, `server/server.py`:**
  - Wires opt-in `mongrel_kv_page` / `mongrel_kv_pages` across OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (rejecting `enabled`/`adaptive` thinking), and OpenAI `/v1/responses` (rejecting `previous_response_id`), while rejecting `/v1/completions` (no system prompt boundary).
  - **Fail-closed runtime honesty:** On `Frontend.chat_job`, if the connected native backend does not advertise live Metal tensor-pool injection (`supports_mongrel_kv_injection`), validated MongrelKV requests fail closed with HTTP `400` (`unsupported_mongrel_kv_runtime`) rather than silently dropping the injected KV/state prefix.

## Verification

All host-side C++20, Python, CLI, architecture, and conformance verification ran on Linux:

1. **Architecture & Layer Budget Check:**
   ```bash
   python3 dev/tools/check_architecture.py
   ```
   Result: `runtime/engine: 30034 production lines, budget 31312` -> `backend architecture: PASS`.

2. **C++20 Conformance, Security, Confinement & DFlash2 Guard Suite (Clang++ ASan + UBSan):**
   ```bash
   clang++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all \
     -Iruntime -isystem ../mongrelkv/c \
     dev/tests/engine/mongrelkv_test.cpp runtime/MongrelKvCodec.cpp \
     runtime/engine/MongrelKv.cpp runtime/model/DraftContextPlan.cpp \
     -o /tmp/splash_mongrelkv_test -lm && /tmp/splash_mongrelkv_test
   ```
   Result: **ALL PASS (0 ASan/LSan leaks, 0 UBSan errors)** covering:
   - All 11/11 positive conformance vectors bit-exact FP32 SHA-256 loaded dynamically from `vectors.json` (`5` MKKV, `3` MHSP, `3` CHSP).
   - All 33/33 negative conformance vectors failing closed (including canonical MKKV `int8_g32`, spoofed `is_global`, `MHSP` `prefix_sha_mismatch`, `CHSP` header/pattern/NUL checks, and corrupt blobs against incompatible targets).
   - All 3/3 FP64 RoPE vectors + Bolt E4B `globalRopeDim=128` 384-dim bit-exact preservation + `P_orig` (`captured_token_origin`) zero/negative/local-SWA/post-RoPE-K-norm checks + multi-page contiguous composition & cross-tenant rejection.
   - Pretty-printed canonical HMAC, bound security bundle, `<model_root>/mindfall_base_fingerprint.json`, duplicate JSON keys (including `\uXXXX` escapes), unknown top-level keys, unbound HMAC manifests, `> 4 MiB` manifests, hybrid `captured_token_origin != 0`, all 4 hybrid envelope fingerprints, `is_oscar_rv_folded` mismatch, missing `.raw` sidecar, and POSIX traversal / symlink / intermediate-dir symlink / symlinked manifest / NUL byte / `mkfifo` rejection.
   - Circular 64-entry `MHSP` `indexer_ring`, exact `ple_token_history`, partial-presence GDN layer rejection, and checked FP16/BF16 narrowing overflow rejection.
   - Full `UnsupportedArchitecture` & `UnsupportedRuntime` matrix (`CHSP` rejected on all Splash families; 4-bit KV & BF16 recurrent state rejected).
   - `MongrelKvPrefixGuard` DFlash2 suffix `DraftContextPlan` + rollback floor clamping + `SplashMongrelKvPool` overflow guard & full hybrid finiteness checks + `kv::kAbsentPage` on SWA layers + volatile zero-scrubbing + normative §5 `cache_salt_golden` parity & `escapeStandardCacheSalt`.

3. **GCC C++20 Codec Compile Check:**
   ```bash
   g++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined \
     -Iruntime -isystem ../mongrelkv/c -c runtime/MongrelKvCodec.cpp -o /tmp/splash_mk_codec_gcc.o
   ```
   Result: **0 warnings, 0 errors.**

4. **Python Server, Protocol, CLI Options & Launcher Stdlib-Only Suites:**
   ```bash
   PYTHONPATH=../mongrelkv/python:. python3 -m unittest \
     dev/tests/server/test_mongrelkv.py dev/tests/server/test_protocol_python.py -v
   python3 -m compileall -q server install dev/tests/server/test_mongrelkv.py
   ```
   Result: **49/49 PASS** (`15` `test_mongrelkv.py` + `34` `test_protocol_python.py`), **17/17 PASS** on `dev/tests/server/test_serve_options.py` (with Linux `libproc`/`TCP_KEEPALIVE` shim), and stdlib-only launcher check (`python3 -I -S`) **PASS**.

### Platform Scope Note (macOS Apple Silicon / Metal)
- This environment is Linux (`x86_64`) without an Apple Silicon / macOS Metal SDK, so macOS Objective-C++ / Metal targets (`serve-native`, `native_arguments_test.cpp` linked with Metal runtime, and `test_sampling.py` `select.kqueue()` live server tests) were not compiled or executed on macOS hardware here.
- Extending the binary engine pipe protocol (`server/protocol.py` / `runtime/engine/Protocol.hpp`) and Metal `KvCache`/`StateCache` device upload kernels for live end-to-end GPU page injection is intentionally left for a follow-up macOS Metal PR; until that lands, Splash validates every MongrelKV request and fails closed with HTTP `400` (`unsupported_mongrel_kv_runtime`) rather than silently ignoring the injected prefix.
