# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

Splash runs coding agents and OpenAI- or Anthropic-compatible applications
on a single Mac. It combines [DFlash2](https://inco.ai/blog/dflash2/)
speculative decoding with specialized Metal kernels, continuous batching,
and automatic memory management.

Splash reuses cached prefixes across requests and conversations, even under
memory pressure.

## Quick start

[Download the Splash desktop app](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
for an Apple M3 or newer on macOS 26.4 or later, open the disk image and drag
Splash into Applications.

Install the CLI with [Homebrew](https://brew.sh) and start a model:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

See recommended models for Macs with [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs)
or [24 GB](docs/performance.md#smaller-ggufs-on-24-gb-macs) of memory.

The first run downloads the model and its matching draft. Later starts reuse
both. See [storage requirements](docs/server.md#model-storage).

Once it prints `Ready`, leave this terminal open. Open <http://127.0.0.1:8000>
in your browser, or run an installed coding agent from another terminal:

```bash
splash opencode    # or: splash claude / splash codex / splash hermes / splash pi
```

For a server started with another `--port`, pass the same `--port` to the agent.

Press Ctrl+C in the server terminal to stop Splash.
For LM Studio Bionic, follow its [Splash setup guide](https://lmstudio.ai/blog/splash-engine).

## Use the API

OpenAI Chat Completions, Responses and Completions, and Anthropic Messages,
with streaming, tool calls, JSON Schema output, and base64 images and PDFs:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
    "messages": [{"role": "user", "content": "Explain speculative decoding in one sentence."}]
  }'
```

Reasoning follows the model’s default. In Chat, use `"reasoning_effort": "none"`
to disable it on models with a thinking switch. Flint decides for itself, and
Inkling-2-Mini may still reason briefly. In Anthropic Messages, use `thinking`.

[Reasoning settings](docs/server.md#default-reasoning-effort) ·
[Tool calls](docs/api.md#tool-calls) ·
[API details](docs/api.md)

## Make images and videos

On this Mac too, without a server. `splash create` opens
[a page](docs/generate.md#on-a-page) for it in your browser, and `splash comfyui` your
[ComfyUI](docs/generate.md#comfyui) with Splash behind its loaders. Or by a command:

```bash
splash generate 'a red fox in snow' --model Comfy-Org/Z-Image-Turbo --output fox.png
splash generate 'waves break on black sand at dusk' --output waves.mp4
```

The first run of a model downloads it: 14.6 GB for this image model, and 58.4 GB for
videos, which come with sound. Sizes and licenses differ, and some licenses exclude
countries or commercial use: [the models](docs/generate.md#models). Images can be
edited too, and videos made from images, videos and sounds of yours:
[all options](docs/generate.md#options). They build on
[the work of many others](docs/generate.md#credits).

## Models

Splash automatically selects a matching DFlash2 draft for each model below.

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Muse-Glimmer-1.5-30B | [`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/main) | [`mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

Use `--model OWNER/REPO:VARIANT` to select a GGUF variant.

- **Weights** · Splash also supports compatible [AWQ, GPTQ, AutoRound and compressed-tensors](docs/models.md#integer-targets)
  checkpoints, [block-scaled FP8](docs/models.md#fine-grained-fp8-targets), MXFP4, MXFP8, NVFP4 and [BF16/F16](docs/models.md#16-bit-weights).
  Qwen4-35B-A3B also loads [oQh v2](docs/models.md#oqh-v2) checkpoints.
- **[LoRA](docs/models.md#lora-adapters)** · Add `--lora DIR` to apply a PEFT adapter without changing the base weights.
- **[Mac app](docs/package.md#desktop-app)** · Open **…** next to a model to choose a chat template or load a LoRA adapter
  or DFlash2 draft from disk or Hugging Face.

[All supported formats](docs/models.md#upstream-model-loading) ·
Models tested on [16 GB](docs/performance.md#smaller-ggufs-on-16-gb-macs) and
[24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

To serve local files offline, point Splash at a GGUF file or model directory:

```bash
splash serve --model local/qwen \
  --model-dir /models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --draft-model /models/Qwen3.8-27B-DFlash2
```

This prepares local files without contacting the Hub; `--model` is the name
reported by the API. Omit `--draft-model` to use the family's draft from the
Hub cache, or add `--mmproj /models/mmproj-BF16.gguf` for a GGUF's vision.
See [local model files](docs/models.md#local-model-files) for details.

## Settings

Splash sizes memory and context automatically. Qwen4 and Muse Glimmer support
up to 1,048,576 tokens when memory permits. To override a setting, pass it to
`splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model loaded while idle (default timeout: 10m). |
| `--max-context 100K` | Set the context limit. |
| `--max-concurrent-requests 16` | Answer up to 16 requests at once. Default: 4, at most 64. |
| `--language-only` | Skip vision and serve text only. |
| `--kv-format` | INT8 (default), BF16, or [4-bit](docs/server.md#kv-cache-precision). |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: INT8. |
| `--activations bf16` | Use BF16 activations. |
| `--disable-ane` | Prefill on the GPU alone. |
| `--max-cache-disk 16G` | Cap the SSD cache (auto: up to 32 GiB). Use `0` to disable. |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Qwen4-35B-A3B, Inkling-2-Mini and Muse Glimmer default to BF16 activations.
Other models use `auto`. Eligible models use the Neural Engine for prefill
when faster.

The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
[Concurrent requests](docs/server.md#many-requests-at-once) ·
[KV precision](docs/server.md#kv-cache-precision) ·
[SSD cache](docs/server.md#ssd-cache) ·
[Advanced memory settings](docs/server.md#memory-and-context)

## Performance

Selected SPEED-Bench coding prompts over HTTP on M5 Pro:

- **Splash 1.0** measured the 35B and 27B on a 16-core GPU with 48 GB. Ratios are against the next-fastest engine in the launch benchmark.
- **Splash 1.4.0** measured Flash-Next Q2_0 on a 20-core GPU with 64 GB. Ratios are against Strata serving the same GGUF.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B | Qwen3.8-Flash-Next |
| --- | ---: | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) | 95 tok/s (1.3×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) | 1,312 tok/s (1.3×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) | 171 ms (212×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) | 171 tok/s (2.4×) |

[Launch benchmarks](https://inco.ai/blog/splash/) ·
[Flash-Next benchmark](https://github.com/incoai/splash/releases/tag/1.4.0) ·
[Run benchmarks locally](docs/validate.md#local-benchmarks) ·
[Compare engines on your Mac](docs/validate.md#speed-against-other-engines)

### GGUF against llama.cpp

Same Unsloth UD-Q4_K_M weights on Metal. Decode speed in tok/s:

| Model | Engine | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | --- | ---: | ---: |
| 27B | llama.cpp | 16 | 17 |
| | llama.cpp with MTP | 27 | 20 |
| | **Splash** | **74** | **92** |
| 35B-A3B | llama.cpp | 69 | 66 |
| | **Splash** | **175** | **209** |

That is **2.5–3.2×** as fast on the 35B and **4.5–5.3×** on the 27B
(**2.7–4.6×** against MTP).

**Closely matches llama.cpp's predictions.**

| Next-token agreement ↑ | 27B | 35B-A3B |
| --- | ---: | ---: |
| llama.cpp: CPU vs. GPU | 97.8% | 96.5–96.9% |
| llama.cpp: single-token vs. batched | 99.65–99.75% | 97.95% |
| **Splash vs. llama.cpp** | **99.30–99.45%** | **97.83–98.14%** |

The next-token comparison used BF16 KV and `--disable-ane`.
[Benchmark details](docs/performance.md#gguf-against-llamacpp)

## Design

Each supported model pairs a trained DFlash2 draft with Metal kernels for its
shapes. The runtime, scheduler, cache, and API are shared. Weights are
converted to the kernels' layouts as they load, with no copy on disk; kernels
ship precompiled, with no Xcode or local tuning required.
[How Splash works](https://inco.ai/blog/splash/)

## More

- [What’s new in Splash 1.9.1](docs/release-notes/1.9.1.md)
- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
