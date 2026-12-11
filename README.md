# Splash

[![CI](https://github.com/incoai/splash/actions/workflows/ci.yml/badge.svg)](https://github.com/incoai/splash/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Apple%20silicon-black.svg)](#quick-start)

**A local inference engine for Apple silicon, built around the model.**

Splash runs coding agents and OpenAI or Anthropic compatible applications on
one Mac. It combines [DFlash 2](https://inco.ai/blog/dflash2/) speculative
decoding, specialized Metal kernels, and automatic memory planning, with
vision, tool calling, and a built-in chat page.
It reuses cached prefixes and batches concurrent requests automatically.

## Quick start

[Download the Splash desktop app](https://github.com/incoai/splash/releases/latest/download/Splash.dmg)
for an Apple M3 or newer on macOS 26.4 or later, open the disk image and drag
Splash into Applications.

Install the CLI with [Homebrew](https://brew.sh) and start a model:

```bash
brew install incoai/tap/splash
splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
```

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

## Models

Splash supports these model families, with a matching DFlash2 draft selected
automatically:

| Model | GGUF example | MLX example |
| --- | --- | --- |
| Qwen4-35B-A3B | [`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/main) |
| Qwen3.8-27B | [`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit/tree/main) |
| Qwen3.6-35B-A3B | [`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) | [`mlx-community/Qwen3.6-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/tree/main) |
| Qwen3.5-122B-A10B (including Ornith-1.5-122B) | [`unsloth/Ornith-1.5-122B-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/Ornith-1.5-122B-GGUF/tree/main) | [`ornith-ai/Ornith-1.5-122B-MLX-4bit`](https://huggingface.co/ornith-ai/Ornith-1.5-122B-MLX-4bit/tree/main) |
| Qwen3.8-Flash-Next | [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main) | [`mlx-community/Qwen3.8-Flash-Next-4bit`](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit/tree/main) |
| Flint | [`unsloth/flint-GGUF:UD-Q4_K_XL`](https://huggingface.co/unsloth/flint-GGUF/tree/main) | [`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit/tree/main) |
| Inkling-2-Mini | [`unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main) | [`mlx-community/Inkling-2-Mini-4bit`](https://huggingface.co/mlx-community/Inkling-2-Mini-4bit/tree/main) |

MLX checkpoints support 2-, 3-, 4-, 5-, 6- and 8-bit affine quantization,
MXFP4, MXFP8 and NVFP4, including mixed precision across layers.

GGUFs include Unsloth’s 1–8-bit variants, mixed-precision UD and NVFP4.
Choose a quantized variant with `--model OWNER/REPO:VARIANT`. GGUFs with
more floating-point than quantized weight values are unsupported.

Splash also supports NVFP4 checkpoints from NVIDIA, RadixArk and Unsloth,
and Ternary Bonsai 2 and 2.5 with vision.

[Model formats and compatibility](docs/models.md#upstream-model-loading) ·
[Models tested on 24 GB Macs](docs/performance.md#smaller-ggufs-on-24-gb-macs)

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

## Video

`splash serve --model MiniMaxAI/MiniMax-H3` serves MiniMax-H3, text to video
with audio (768p: 1344×768 or 768×1344; 480p: 832×480, 864×480 or
480×832; 24 fps, 4 to 15 s), optionally from a first frame
and a last frame, through OpenAI's video API, as
an instance of its own: run a language model beside it on another `--port`.
It needs an M5 with 48 GB. The first start converts MiniMax's release into
the engine's int8 format as it reads it (about 83 GB), once. The model ID
without a variant installs Pika H3 Flex's 6-step variant, `:pika-6`, and an
installation made before keeps the variant it holds;
`MiniMaxAI/MiniMax-H3:vdn-8`, OpenVDN's 8-step variant, takes 28 GB on disk
beside the text encoder's package (27.92 GB), which every installation links,
and `:vdn-50`, the 50-step one, is a model of its own (29 GB more). The weights are under the MiniMax H3 Community License, which does
not license their use in the EU, UK, Republic of Korea or the USA.

```bash
curl http://127.0.0.1:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt": "A golden retriever runs along a beach at sunset.", "seconds": "5", "size": "832x480"}'
curl http://127.0.0.1:8000/v1/videos -F prompt='The dog turns to the camera.' \
  -F input_reference=@first.png -F last_frame=@last.png   # last_frame is optional
curl http://127.0.0.1:8000/v1/videos/VIDEO_ID/content -o clip.mp4
```

`splash generate --model MiniMaxAI/MiniMax-H3[:VARIANT] --prompt "..." --out clip.mp4 [--seconds 4..15] [--size WIDTHxHEIGHT] [--seed N] [--preview] [--no-audio] [--first-frame IMAGE [--last-frame IMAGE] | --reference FILE ...]` writes one clip, 10 s at 832x480 by default; references take `MiniMaxAI/MiniMax-H3:pika-ref2va-6`. `splash generate --help` has an example of each.
With a `splash serve` of a video model running on its `--port` (default 8000), `splash generate` sends the clip to that server as a job; without one, it starts a server of the model on a free port for the clip and stops it afterwards.

[Video details](docs/video.md)

`splash serve --model MiniMaxAI/MiniMax-H3-Image` serves the image model at `/v1/images/generations`, and `splash generate --model MiniMaxAI/MiniMax-H3-Image --prompt "..." --out image.png` writes one PNG. [Image details](docs/image.md)

## Settings

Splash sizes memory and context automatically. Qwen4 supports up to 1,048,576
tokens when memory permits. To override a setting, pass it to `splash serve`.

| Option | Purpose |
| --- | --- |
| `--max-memory 28G` | Cap Metal memory use. |
| `--idle-release off` | Keep the model loaded while idle (default timeout: 10m). |
| `--max-context 100K` | Set the context limit. |
| `--language-only` | Skip vision and serve text only. |
| `--kv-format bf16` | Use BF16 KV cache (Qwen4: also `nvfp4`). Default: INT8. |
| `--state-format bf16` | Use BF16 recurrent states, half the size. Default: FP32. |
| `--cached-states exact` | Cache recurrent states unquantized. Default: INT8. |
| `--activations bf16` | Use BF16 activations. |
| `--disable-ane` | Prefill on the GPU alone. |
| `--max-cache-disk 16G` | Cap the SSD cache (auto: up to 32 GiB). Use `0` to disable. |
| `--persistent-cache` | Keep the SSD cache across restarts. Off by default. |

Qwen4-35B-A3B and Inkling-2-Mini default to BF16 activations. Other models
use `auto`. Eligible models use the Neural Engine for prefill when faster.

The server listens on localhost without authentication by default. For LAN
access, authentication, browser apps on other origins, and other options, see
[server configuration](docs/server.md#server-configuration) or
`splash serve --help`.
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
[Run benchmarks locally](docs/validate.md#local-benchmarks)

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

- [Documentation](docs/README.md): configuration, API, internals, building, and testing.
- [Issues and feedback](https://github.com/incoai/splash/issues)
- [Apache-2.0](LICENSE). GGUF kernels include MIT-licensed material from
  llama.cpp; see [third-party notices](THIRD_PARTY_NOTICES). Model weights keep their own licenses.
