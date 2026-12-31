# Hot-swappable LoRA

Serve multiple PEFT adapters on one loaded base model. Each request can use the startup default, a named adapter, or the original model. Replacing or unloading a name does not change a response already streaming.

- [Server options](#lora-server-configuration) and [adapter files](#lora-adapters)
- [Walkthrough: register, select, replace and unload](#serving-multiple-adapters)
- [REST API and request fields](#adapter-management)
- [Supported projections and PEFT options](#adapter-compatibility)
- [How the engine applies updates](#lora-updates) and [how to test them](#adapter-hot-swapping)

## LoRA server configuration

`--lora DIR` loads a local PEFT adapter at startup for the Hub or local
target. Requests for the configured model use this default unless explicitly
overridden; without `--lora` they use the base weights. The startup adapter
does not require `--lora-root`. See
[LoRA adapters](#lora-adapters) for supported files, targets and
compatibility requirements.

Start the server from the CLI, not the desktop app, to enable live management.
`--lora-root DIRECTORY` enables registration, replacement, listing and
unloading of named adapters without restarting the server or reloading the
base model. The root must already exist and be a directory. Registration
takes a relative path to an existing directory under that root; the resolved
path, including any symlinks, must remain under the root. Paths refer to the
server's filesystem, not the client's, and live management does not download
adapters. The server process must be able to read their files. The special
name `base` is reserved. A live name is selected explicitly per request; it
does not change the startup default. See the
[walkthrough](#serving-multiple-adapters) and
[adapter management API](#adapter-management).

If registration reports `host memory reserve protected`, inspect
`memory_governor.system_pressure`, `growth_allowed` and `host_headroom_bytes`
in `/status`. A running base model can serve while the governor refuses new
adapter allocations, even with room under the Metal budget. Retry once host
pressure is normal and growth is allowed. On a model with streamed experts,
leave more room at startup with a smaller `--expert-memory`. For example,
on a 36 GiB M3 Max, `--expert-memory 4G --ple-memory 1G` allowed both
[Qwen4 adapters](#real-adapter-pairs) to register when automatic
sizing did not. This trades residency for more SSD reads; it does not change
the governor's limits.

Management routes require `--lora-root` and accept only loopback or UNIX
socket clients, as well as the configured API key. A reverse proxy on the
same host can appear as a loopback client: restrict access to management
routes at the proxy too. Generation clients permitted to use the API can
select registered names. Treat the adapter root and its contents as trusted
server-side inputs and restrict who can change them. Live registrations are
held by the engine, not saved as server configuration; register them again
after a server or engine restart. The startup adapter is loaded again at
engine startup.

If management returns 404, set `--lora-root` and restart the server; for
403, connect locally or through the UNIX socket. For 401, check the API key.
For a path error, check that the directory exists under the root after
resolving symlinks and is readable by the server. For an adapter rejection,
check the reported error and the [supported adapter requirements](#lora-adapters)
against the selected base. Registration is serialized: if it reports busy,
wait for the other registration to finish before retrying. If a mutation
returns `adapter_outcome_unknown` or its connection is lost, inspect the
adapter list before retrying, since it may have completed. Unloading a name
does not change requests already using its version.

## LoRA adapters

`splash serve --lora DIR` applies one PEFT adapter to a Hub or local target.
Pass a local directory containing `adapter_config.json` and
`adapter_model.safetensors` or an adapter index and its safetensors shards.
The [desktop app](package.md) can also fetch
these files from Hugging Face. Use an adapter trained for the selected target.
Splash checks `base_model_name_or_path` against the prepared model name or
repository. A local training path does not identify a checkpoint by itself.
If you have independently confirmed the adapter matches that base, place a
`splash_base_binding.json` alongside the adapter with `target_model_sha256`
set to the fingerprint reported for that prepared target **without an adapter**.
This binding does not override graph or tokenizer compatibility checks.

The app keeps a record of each downloaded adapter or draft by Hub commit.
A complete download works offline. If a file goes missing or fails validation,
download the component again while online. As long as the local Hub cache
still points to the same commit for `main`, Splash repairs that commit,
including `mask_embedding.safetensors` for drafts that supplied it. If the
cached branch has moved, the new download can select another revision.
A failed download leaves the current selection in place.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --offline \
  --lora /models/my-adapter

splash serve --model local/qwen-coder \
  --model-dir /models/Qwen3.8-27B-4bit \
  --lora /models/my-adapter
```

Splash leaves the base weights intact. For an ordinary LoRA projection it
computes `W x + scale × B (A x)` at inference time.
This preserves small corrections that could disappear if merged into
quantized weights. The prepared model records the startup adapter's digest.
Omit `--lora` to use the original model by default.

## Serving multiple adapters

Muse Glimmer 1.5-30B, Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen3.6-35B-A3B
and Qwen4-35B-A3B support both startup and per-request adapters. For Muse
Glimmer, select a PEFT adapter for the language model, not the vision tower
or DFlash assistant. The assistant continues to use the original head.

Use `--lora-root` to switch adapters without restarting Splash. One client can
use the original model while others use different adapters. The server reads
local directories; these requests do not upload weights. Management requires
a loopback client or the server's Unix socket. See the [API reference](#adapter-management)
for authentication, responses and errors.

This example uses the CLI from the checkout, the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli),
`curl` and `jq`. It assumes the default local server without an API key. With
an API key, send its bearer token on every call. In the first terminal, start
with an empty adapter directory and **without** a startup adapter. The first
start downloads the model and draft if needed.

```sh
mkdir -p "$HOME/splash-adapters/27b"
./splash serve --model mlx-community/Qwen3.8-27B-4bit \
  --revision 10c35caafbb80f7dc6a7a432cdd11af10a6d4818 --port 8000 \
  --lora-root "$HOME/splash-adapters/27b"
```

In another terminal on the same Mac, download the PEFT files, not merged
models or GGUF adapters. Use fresh directories so no files from a previous
version remain.

```sh
cd "$HOME/splash-adapters/27b"
hf download superqwen/qwen3.8-27b-swe-lora adapter_config.json adapter_model.safetensors \
  --revision c26577ac18d6f0ba37d728aee6ca5fc1b6d5f09a --local-dir swe
hf download wesjos/Qwen3.8-27B-CuteHuman-LoRA adapter_config.json adapter_model.safetensors \
  --revision edd19281921cfce873277368bc1c6b233a57f21c --local-dir cute
jq -r .base_model_name_or_path swe/adapter_config.json cute/adapter_config.json
```

Both configs name `Qwen/Qwen3.8-27B`, not the MLX repository. Confirm that
this is the original checkpoint used for the [quantized target](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/10c35caafbb80f7dc6a7a432cdd11af10a6d4818).
**Only after confirming that match**, bind the two local copies to this
installation. The fingerprint identifies the prepared target, not the Hub
revision. Never copy it from a different installation to clear an error.

```sh
url=http://127.0.0.1:8000
curl -fsS "$url/status" | jq -e '.identity.kv | {target_model_sha256} |
  select(.target_model_sha256 | test("^[0-9a-f]{64}$"))' > swe/splash_base_binding.json &&
  cp swe/splash_base_binding.json cute/splash_base_binding.json
```

In the same terminal, register two names. Send the same prompt to each
adapter and to the base model, then switch `coding` to the second adapter.

```sh
post() {
  curl -sS --fail-with-body "$url/v1/$1" -H 'Content-Type: application/json' -d "$2"
}
post adapters '{"name":"coding","path":"swe"}'
post adapters '{"name":"friendly","path":"cute"}'
curl -fsS "$url/v1/models" | jq -r '.data[].id'
for name in mlx-community/Qwen3.8-27B-4bit coding friendly; do
  post chat/completions "{\"model\":\"$name\",
    \"messages\":[{\"role\":\"user\",\"content\":\"Write a test for reversing a list.\"}],\"max_tokens\":128}"
done
post adapters '{"name":"coding","path":"cute"}'
curl -fsS "$url/v1/adapters" | jq .
post adapters/unload '{"name":"friendly"}'
post adapters/unload '{"name":"coding"}'
```

At the list step, `coding` and `friendly` should now have the same `version`.
Unloading `friendly` leaves `coding` usable. See [validation](#adapter-hot-swapping) for additional adapter pairs and checks.

Paths are relative to `--lora-root`. Register the same name with another
path to replace it. A request keeps the version selected when the engine
pins it before tokenization, even after replacement or unload. Cache reuse
follows the active update, not the name: an aLoRA adapter without its
invocation can reuse base prompts. Use different `cache_salt` values to
isolate otherwise identical requests. Unload removes the name for subsequent requests;
register again to reload it. On generation and scoring requests,
choose the registered name in your client's model picker or send it as `model`.
With the configured model ID, `"lora_adapter":"base"` bypasses a startup adapter.

Adapter registration and unload have a 30-second command deadline. If a
mutation returns `adapter_outcome_unknown`, or its connection is lost before
a response, it may have completed just before the deadline. Inspect
`GET /v1/adapters` before retrying. Splash prepares one registration at a
time. Until it publishes a replacement, new requests still select the
previous version of that name.

## Adapter management

Start with `--lora-root DIR` to enable these endpoints. They accept only
loopback or Unix-socket clients and require the configured API key, if any.
Registration reads an existing local PEFT adapter directory; it does not
download one. See [serving multiple adapters](#serving-multiple-adapters)
for a walkthrough and [server options](#lora-server-configuration) for startup configuration.

| Method and path | JSON body | 200 response |
| --- | --- | --- |
| `GET /v1/adapters` | None | `{"adapters":[{"name":"coding","version":"…"}]}` |
| `POST /v1/adapters` | `{"name":"coding","path":"code-v1"}` | `{"name":"coding","version":"…"}` |
| `POST /v1/adapters/unload` | `{"name":"coding"}` | `{"name":"coding","version":"…"}` for the removed version |

The list is sorted by name and contains registered aliases, not the startup
adapter or base model. `version` identifies the prepared adapter contents.
Registration replaces an existing name only after preparation succeeds,
including validation of any added tokens against the serving tokenizer and
chat format. A memory refusal identifies the adapter weights or workspace,
the requested bytes and the cause (engine budget, host memory reserve or
Metal driver). This size is one reservation, not the whole adapter.
Registration and unload have their own bounded capacity, so
streams occupying every generation slot do not prevent an adapter change.
Only one registration is prepared at a time; another registration, or an
unload of its name while it is being prepared, is refused.

Both POST bodies must contain exactly the fields shown and be JSON. A name
must be a valid served model ID (for example, `coding` or `team/coding`), at
most 128 UTF-8 bytes. Whitespace, control characters, `\`, `%`, `?`, `#` and
empty, `.` or `..` path components are not allowed. `base` is reserved.
`path` must be a nonempty relative path to an existing directory
under `--lora-root`; symlinks are resolved and may not escape the root.
The resolved UTF-8 path is limited to 4096 bytes. Adapter compatibility,
memory and registry capacity also limit what can be registered.

For standard clients, register a name such as `coding` and use it as the model
ID. `GET /v1/models` lists it; `GET /v1/models/coding` describes it. Send
`"model":"coding"` without any extra fields. Registration cannot shadow a
configured model ID or alias. Unload removes the ID from discovery; a new
request for it returns 404 `model_not_found`, not a base-model response.
Selecting two different adapters via `model` and `lora_adapter` is an error (400).

For clients using a configured model ID, the explicit selector remains available.
Send `lora_adapter` as a top-level string on Chat Completions, text
Completions, Responses, Messages, both count-tokens endpoints, `/tokenize`,
`/apply-template`, `/v1/judgments` and `/v1/systemone`. A registered name
selects that version; `"base"` selects the base model even with a startup
`--lora`. Omitted, `null` or empty selects the startup adapter, or the base
model if none was configured. The selector is valid UTF-8, at most 128 bytes
and contains no NUL. Prompt-only endpoints use the selected adapter's
tokenizer additions; they do not run inference. Each Responses follow-up
selects independently, including one using `previous_response_id`.

Selection is pinned before request preparation. An in-flight request,
including a stream, keeps its selected version through replacement or unload;
subsequent requests select the published version, or fail if the name was
unloaded. Cached prompts are separated by the computation actually used.
An aLoRA request without its invocation sequence uses the base cache, even
if it named an adapter. Use different `cache_salt` values to prevent reuse
even for identical computations. See [LoRA updates](#lora-updates).

Without `--lora-root`, management returns 404; a nonlocal client gets 403,
and missing or invalid authentication gets 401 when enabled. Invalid bodies,
paths, adapters, unknown names, busy registration and capacity refusals
return 400. An unknown selector also returns 400 before streaming begins,
in the endpoint's usual error format. Other server and engine errors follow
[errors](api.md#errors). Management commands have a 30-second deadline. A mutation
can return 503 `adapter_outcome_unknown` without `Retry-After`, or lose its
connection after committing: inspect `GET /v1/adapters` before retrying rather
than blindly repeating it.

## Adapter compatibility

An ordinary linear LoRA module has one `.lora_A.weight` and one `.lora_B.weight`, F32, F16 or
BF16, of the shapes its projection and rank require. After the optional
`base_model.model.` prefix, both tensors must name the same module. A
decoder module follows `layers.N.`, `model.layers.N.` or
`model.language_model.layers.N.`, where `N` is the layer number. The head's
whole name is `lm_head`.

In `adapter_config.json`, `rank_pattern` overrides `r` and `alpha_pattern`
overrides `lora_alpha` independently for each module. Ranks are integers
from 1 to 256. Alpha and the scale (`alpha / r`, or `alpha / sqrt(r)` for
rsLoRA) must be positive and finite. Each pattern key matches the module
name after the optional prefix or a suffix starting after a dot, such as
`linear_attn.out_proj`. Patterns are regular expressions; the first matching
key in each map wins. A factor for a module excluded by `exclude_modules`
is an error.

Splash accepts the following modules. For example, the query projection
on layer 3 is `layers.3.self_attn.q_proj`.

| Component | Module prefix | Projection names |
|---|---|---|
| Attention | `self_attn.` | `q_proj`, `k_proj`, `v_proj`, `o_proj`; Muse Glimmer's `gate_proj` |
| GDN | `linear_attn.` | `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj` |
| Dense FFN | `mlp.` | `gate_proj`, `up_proj`, `down_proj` |
| MoE shared expert | `mlp.shared_expert.` | `gate_proj`, `up_proj`, `down_proj` |
| MoE routing | `mlp.` | `gate`, `shared_expert_gate` |
| Attention indexer | `self_attn.indexer.` | `index_qk_proj` |
| Per-layer embedding | `ple.` | `key_proj`, `value_proj` |
| Hyper-connections | `attn_hyper_connection.`, `mlp_hyper_connection.` or final `hyper_connection_mixer.` | `input_mix_weight_down`, `input_mix_weight_up` |
| MoE routed expert | `mlp.experts.N.` | `gate_proj`, `up_proj`, `down_proj` |
| Vocabulary head | None | `lm_head` |
| Token embedding | None | `embed_tokens` |

Muse Glimmer keeps the attention's output gate in a module of its own,
`self_attn.gate_proj`, beside the FFN's `mlp.gate_proj`. Splash tells the
two apart by their prefix, so a name without one is refused. The Qwen
families' `q_proj` holds that gate, and they take no `self_attn.gate_proj`.

Shared expert updates require a non-looped, single-slice shared expert.
Routed updates can target individual experts or packed PEFT parameters
(`target_parameters`): packed `gate_up_proj`, `gate_proj`, `up_proj`, or `down_proj`.
The expert number follows the model's logical expert, not its temporary memory slot.

DoRA (`use_dora`) and trained B bias (`lora_bias`) cannot be combined.
DoRA needs resident base weights; routed DoRA needs individually named
experts. With `bias: "all"`, include the trained `linear_attn.dt_bias`
for every recurrent layer. With `modules_to_save`, saved linear decoder
projections, `lm_head` or `embed_tokens` replace those weights for the
selected request. `trainable_token_indices` can replace existing embedding
rows. An adapter can append ordinary tokens at consecutive unused IDs
within the model's existing vocabulary capacity. Supply the tokenizer
additions, the saved `lm_head`, and either the saved `embed_tokens` or
trained rows for every added ID. Existing IDs, special tokens and templates
must be unchanged. An aLoRA adapter cannot change the tokenizer.
The server selects the adapter before tokenization and keeps that version
through the last streamed token or score, even if its alias changes.
An aLoRA adapter (`alora_invocation_tokens`) applies from the start of the
last occurrence of its invocation sequence in the prompt. With no occurrence,
the request runs on the base weights.

Inkling 2, vision towers and multi-token prediction heads do not take LoRA
updates. Unsupported settings such as `fan_in_fan_out`, or missing, duplicate
or incompatible tensors, reject the whole adapter. A saved replacement and
LoRA factors cannot both target the same linear projection. For
`layers_to_transform`, saved factors must match the selected layers and
any `layers_pattern`. A factor for an excluded module or parameter is refused.

Splash applies the saved A and B matrices to the original base weights.
It accepts boolean `init_lora_weights` values and the `gaussian`, `eva`,
`orthogonal`, `mica` and `nora` initializers. For PiSSA, OLoRA, CorDA or
LoftQ, export a standard LoRA update for the original base model before
loading it. Editing the configuration alone does not convert the weights.

An adapter trained on the unquantized model works with supported GGUF and
MLX quantizations of that model. On [oQh v2](models.md#oqh-v2) bases, LoRA can target ordinary projections, but not fused trellis experts. DoRA cannot target trellis weights. A
bundled `chat_template.jinja` must match the prepared target's file. Splash
does not switch templates per adapter. A separate [custom chat template](models.md#custom-chat-templates)
selected with `--chat-template-file` changes rendering server-wide; it does
not make a mismatched adapter template acceptable.

The DFlash2 draft uses the original weights, including the original
vocabulary head. The adapted target checks every proposal. If the adapter
changes which tokens the target prefers, it may accept fewer draft tokens.

If the adapter changes any dense FFN gate, up or down projection, Splash
runs the dense FFNs on the GPU. Adapters that leave these projections
unchanged can still use [Neural Engine prefill](internals.md#neural-engine-prefill).

Splash pads adapter ranks to multiples of 32. Active adapters stay in memory
when `--idle-release` or `POST /v1/memory/release` releases the base weights.
See [LoRA updates](#lora-updates) for the compute and memory
requirements.

## LoRA updates

[LoRA adapters](#lora-adapters) run through the existing target,
scheduler and memory governor, not a separate engine or merged base weights.
The startup adapter is attached to the target; runtime registration prepares
immutable versions beside it. The native runtime maps names to versions, and
a request or internal tokenizer lease pins its selection. Replacing or
unloading a name does not change a pinned request; the old version lives until
its last owner releases it. Preparation and validation finish before a new
version is published, so failure leaves the previous name in place. Identical
content can share a resident version. See [adapter management](#adapter-management)
and the [multi-adapter walkthrough](#serving-multiple-adapters).

Registration admits actual adapter allocations and reusable workspace through
the memory governor, including scratch for gathered rows, projection sums and
expert updates as needed. Workspace can grow for a new version and is released
once no runtime adapter, lease, in-flight version or registration needs it.
DoRA preparation needs resident base weights. The cache identity includes the
immutable computation fingerprint, not the replaceable name. Activated LoRA
also keys the position of the last invocation, where its update starts. Without
an invocation it uses the explicit base key, so even two different inactive
adapters can reuse the same base prefix. Distinct `cache_salt` values separate
these requests too. The keys govern cached blocks and shared prefill.

Routed experts preserve the precision of F16 and F32 factors rather than
rounding them to BF16. For ordinary linear projections the
[loader](../runtime/model/LoraAdapter.cpp) packs factors in BF16,
distributes the scale between `A` and `B`, and pads rank to a
multiple of 32. GDN `in_proj_b` and `in_proj_a` share a segment with combined
ranks. Muse Glimmer's query and attention gate share one update, with the gate
rows after the query rows, even when a GGUF stores them in separate segments.
GGUF GDN output `A` columns are reordered for the value heads. Zero
factors are still validated and hashed but need no low-rank update. DoRA
ratios, supported biases, saved modules and embeddings have their own paths;
they are not simply merged into the base image.

For an adapted linear projection, `LinearPlan::sums` writes base `W x` in
FP32 before its epilogue. `lora::addUpdates` gathers owner rows when needed,
computes `t = A x` in BF16 scratch, and a
[`lora_tile` kernel](../runtime/metal/kernels/shared/lora.metal) adds `B t`
to the FP32 sums before the residual or gated activation and final rounding.
The head can update FP32 logits in place. Base and differently adapted rows
can therefore run in the same command. Adapted gate/up projections run
sequentially and reuse scratch.

For a supported shared expert, affected layers recompute its dense FFN and
replace its routed shared rows before the normal combine applies the scalar
gate. Routed-expert updates instead compute low-rank intermediates for the
grouped expert rows and apply each owner's expert-specific update in the
gate/up and down passes. Router and shared scalar projections use the ordinary
linear update path. A dense FFN update or saved FFN replacement disables the
[Neural Engine split](internals.md#neural-engine-prefill) for affected work; other
updates need not disable it.

Use the server and engine from the same checkout. Wire version 22 carries the adapter name and lease. The request layout is not compatible with Splash 1.9.3 or earlier.

## Adapter hot-swapping

From a [source build](server.md#build-and-run), run these checks on a
supported GPU, one at a time. No downloaded model or adapter is needed.

```sh
python3 dev/tools/check_architecture.py
make build/engine-tests/protocol build/engine-tests/native-engine-loop
build/engine-tests/protocol dev/tests/engine/protocol_golden.txt
build/engine-tests/native-engine-loop
make build/engine-tests/lora-peft build/engine-tests/lora-projection \
  build/engine-tests/saved-lora-modules build/engine-tests/gguf-moe
(
  set -e
  export MTL_SHADER_VALIDATION=1
  tests=build/engine-tests
  lib=build/splash.metallib
  "$tests/lora-peft" "$lib" muse muse-head-bias graph-targets qsa-projection layers owners shared routed-import refusals plan live
  "$tests/lora-projection" "$lib" peft-epilogue
  "$tests/saved-lora-modules" "$lib"
  for section in router-lora shared-lora routed-lora; do
    "$tests/gguf-moe" "$tests/production-and-test.metallib" "$section"
  done
)
```

`muse` checks separate attention and MLP gates, including the case where
queries and attention gates have different storage formats. `muse-head-bias`
checks the output multiplier on a trained head bias at startup and registration.
`layers` checks selected projections against a CPU calculation. `owners`
checks rows from different requests against single-adapter runs and counts
base projections. `live` serves synthetic weights through the native engine:
look for the original scores after replacement, separate cached prefixes and
release of adapter memory. The MoE cases check routing, shared experts and
routed experts after moving them between slots.

### Real adapter pairs

These are serving checks, not quality rankings. The links pin each target
and its two PEFT adapters. Run each pair on a supported Mac.

| Target | Adapter A | Adapter B | Memory options |
|---|---|---|---|
| [mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/10c35caafbb80f7dc6a7a432cdd11af10a6d4818) | [superqwen/qwen3.8-27b-swe-lora](https://huggingface.co/superqwen/qwen3.8-27b-swe-lora/tree/c26577ac18d6f0ba37d728aee6ca5fc1b6d5f09a) | [wesjos/Qwen3.8-27B-CuteHuman-LoRA](https://huggingface.co/wesjos/Qwen3.8-27B-CuteHuman-LoRA/tree/edd19281921cfce873277368bc1c6b233a57f21c) | Auto |
| [mlx-community/Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/38740b847e4cb78f352aba30aa41c76e08e6eb46) | [jasonzhanglll/qwen3.6-35b-a3b-swe-lora-sft-v01](https://huggingface.co/jasonzhanglll/qwen3.6-35b-a3b-swe-lora-sft-v01/tree/1538b3af4db61be6405c2b4193f2118fee8c1d3c) | [henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B-LoRA](https://huggingface.co/henrywch2huggingface/LE_Morals-Guard-Qwen3.6-35B-A3B-LoRA/tree/b00a8737f87d4eb5ef1b7d7f2db111c36de8a477) | `--expert-memory 4G` |
| [mlx-community/Qwen4-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) | [harness-hub/Qwen4-35B-A3B-codex-adapted-xhigh-preview](https://huggingface.co/harness-hub/Qwen4-35B-A3B-codex-adapted-xhigh-preview/tree/96ceefb1453a3d56deb6c6063eb26d6347dd2d8b) | [AtomicChat/Qwen4-35B-A3B-Pi-LoRA](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA/tree/ae51b31112e4eb683e09bea57301e7ea4116f939) | Auto |
| [NovaeonStudio/Qwen3.8-Flash-Next-GSQ-RCO-Q2-mlx](https://huggingface.co/NovaeonStudio/Qwen3.8-Flash-Next-GSQ-RCO-Q2-mlx/tree/b0ad2b73fc763c2216829c9a17f48fc1f03ded86) | [nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA](https://huggingface.co/nchapman/Qwen3.8-Flash-Next-Swift-1.5-LoRA/tree/e1b78fb3765dfe0fe7934823f0b0ee4115e3ce48) | [nchapman/Qwen3.8-Flash-Next-Heretic-LoRA](https://huggingface.co/nchapman/Qwen3.8-Flash-Next-Heretic-LoRA/tree/e98a40d143b2133c90e6284721867d870f0fe1c9) | `--expert-memory 12G --ple-memory 1G` |
| [seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit](https://huggingface.co/seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit/tree/d9104ae7bbff869ab182e12ae97e244d275c18b5) | [verycoololiver/Muse-Glimmer-1.5-30B-Fable-5.1-Coder-Distill-LoRA](https://huggingface.co/verycoololiver/Muse-Glimmer-1.5-30B-Fable-5.1-Coder-Distill-LoRA/tree/3bbac95c8cbb215f4575419e9111086711b17a68) | [jamesarslan/Muse-Glimmer-1.5-30B-Pi-Agent-LoRA](https://huggingface.co/jamesarslan/Muse-Glimmer-1.5-30B-Pi-Agent-LoRA/tree/cbb3fa63c64b3239ebb0bc9ccf9e1c4f887eb283) | Text only, BF16 assistant |

For Muse Glimmer 1.5 use `--language-only` and the
[Meta BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c).
The target is an MLX repack of Meta’s INT4 weights. The two adapters name the
original Meta and Unsloth checkpoints respectively, not the repack. Check that
origin before supplying a binding for each local adapter. Both sets include
`self_attn.gate_proj` and `mlp.gate_proj` in all 52 layers.

Follow [Serving multiple adapters](#serving-multiple-adapters) for
one row at a time. Use the linked revisions, not the latest Hub versions.
Check the training checkpoint before binding each pair to its quantization;
a local path in a config (as in Morals-Guard) is not evidence of compatibility.
Use `--verify-rows all --max-context 4096 --disable-ane --max-cache-disk 0`
plus the indicated memory flags. Keep the server running. Start the following
checks before the walkthrough's replacement and unload steps.

1. Record `instance.id`, `transport.restarts`, `weights.restores` and
   `memory_actual.allocated_bytes` from `GET /status`. Save the two distinct
   versions from `GET /v1/adapters`. Try to replace A with an incomplete
   adapter: expect a rejection and the same A version in the list.
2. With A selected, use `temperature: 0` and `stream: true`. After the first
   output, replace A's name with B's directory and unload B's original name
   from another terminal. Check `/status` still shows the stream in progress.
   Register A under a separate name. Replay the same prompt with A using
   `temperature: 0` and the same token limit. Use a different, unused
   `cache_salt` on **each** run so both start cold. With the same batching
   and verification settings, compare the assembled stream with A's replay.
3. Test the cache separately with a new salt, held fixed for this step.
   Send the same chat prompt of several hundred tokens twice with A, twice
   with the replacement B and once with `base`. Inspect
   `usage.prompt_tokens_details.cached_tokens`. Expect cold, warm, cold,
   warm, cold with room for both prefixes. Do not compare text from cold
   and warm runs to decide which version served a request.
4. Send simultaneous base, A and B requests. Check that
   `scheduler.decode_batches_by_width.b3` increases for a
   three-way decode. For [judgments](api.md#judgment-contracts), compare
   `option_logits` with distinct controls at the **same prefill batch size**:
   score three copies of the same input with just one selection at a time,
   then rotate base, A and B across the three positions. Check the scores
   follow the selections, not their positions. Use fresh cache salts. Confirm
   one scoring batch via `scheduler.prefill_batches`; a decode counter alone
   cannot establish that the judgments ran together. See the
   [Qwen4 scoring control](#qwen4-scoring-control) below.
5. With requests finished, unload both names. Expect an empty list, rejection
   of a retired name and a drop in allocated bytes, not necessarily in the
   process's high-water mark. Reload A and verify the original version.
   The instance ID and restart and restore counters must be unchanged.

### Qwen4 scoring control

For the default-draft check, prepare the text-only Qwen4 target with
`--language-only` and the [incoai DFlash2 draft](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe).
Check the draft in `model.json`: an offline install can select the former
RadixArk draft. Changing drafts changes the prepared fingerprint. After
confirming the target matches, bind local adapter copies to this installation
as described in [Serving multiple adapters](#serving-multiple-adapters).
Check that `metrics.drafted_tokens` and `metrics.accepted_draft_tokens` in
`/status` increase during generation, not scoring.

For step 4, name the Codex adapter `one` and Pi `two`. Send this body to
`POST /v1/judgments`, changing `lora_adapter` for each slot and supplying a
fresh `cache_salt` on every request:

```json
{
  "model": "mlx-community/Qwen4-35B-A3B-4bit",
  "id": "association",
  "state": "The book had a lavender cover and a garden on the front.",
  "question": "What color was the book?",
  "options": [
    {"id":"0","description":"purple"}, {"id":"1","description":"orange"},
    {"id":"2","description":"yellow"}, {"id":"3","description":"red"},
    {"id":"4","description":"green"}, {"id":"5","description":"blue"},
    {"id":"6","description":"white"}, {"id":"7","description":"pink"}
  ],
  "lora_adapter": "base",
  "cache_salt": "control-1-slot-1"
}
```

Run three controls `(base,base,base)`, `(one,one,one)` and `(two,two,two)`,
then `(base,one,two)`, `(two,base,one)` and `(one,two,base)`. To group a
triple on an otherwise idle server, start a separate one-token completion
with a fresh prompt. While it is prefilling, queue the three judgments in
order without waiting for earlier responses. Verify four submissions and
exactly two prefill batches in total: the first prompt and the triple. If
the layout differs, the scores are not comparable. For each mixed response
compare all eight `option_logits` with its selection's control at the same
position. Check that the three control vectors are distinct.
