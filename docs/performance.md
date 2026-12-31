# Performance

[Back to Splash](../README.md#performance)

## Splash 1.9.3

New is Mistral 5 Nano; its figures are in the
[release notes](release-notes/1.9.3.md#mistral-5-nano). On the M5 Max and M5 Pro,
Qwen4-35B-A3B reads and writes as fast as in the table for 1.9.2 below, and Muse
Glimmer 1.5's INT4 GGUF gives its first token 5 to 8% sooner.

## Splash 1.9.2

Tokens a second over HTTP, with no other work on the GPU:

| | M5 Max, 1.9.2 | 1.9.1 | M5 Pro, 1.9.2 | 1.9.1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B · writing code | 328 | 284 | 222 | 217 |
| Qwen4-35B-A3B · reading 2K | 7,169 | | 4,332 | 3,432 |
| Qwen4-35B-A3B · reading 8K | 7,500 | 5,267 | 4,286 | 3,459 |
| Qwen4-35B-A3B · reading 32K | 7,609 | | 4,298 | 3,377 |
| Qwen4-35B-A3B · reading 128K | 7,219 | 5,035 | 4,733 | |
| Qwen4-35B-A3B · 4 requests at once, in all | 606 | 531 | 401 | 408 |
| Qwen4-35B-A3B · 64 requests at once, in all | 945 | 764 | 1,141 | |
| Muse Glimmer 1.5 · writing code | 246 | 173 | 155 | 114 |
| Muse Glimmer 1.5 · reading 8K | 1,618 | 1,183 | 1,060 | 814 |
| Muse Glimmer 1.5 · reading 32K | 1,498 | | 920 | 749 |
| Muse Glimmer 1.5 · 4 requests at once, in all | 356 | 320 | 251 | |
| Muse Glimmer 1.5 · 64 requests at once, in all | 557 | 373 | 332 | |

The M5 Max has 32 GPU cores and 36 GB, the M5 Pro 20 and 64 GB, in High Power Mode.
The files are `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` and
`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` with their drafts, under the
default options, but for `--max-concurrent-requests 64` at 64 requests and for the
M5 Pro's 4, with `--state-format bf16` for Qwen4-35B-A3B's 64. The figures are what
[`speed.py`](validate.md#speed-against-other-engines) prints, greedy and without
reasoning: writing, the mean of 16 SPEED-Bench coding prompts; reading, the median
of its cold long prompts; several requests, all output tokens over the whole time.

- Writing depends on the text. On the M5 Max, Qwen4-35B-A3B edits a given file at 657
  tok/s and Muse Glimmer 1.5 extracts JSON at 338 (180 in 1.9.1). Prose is slower: 106
  tok/s with Qwen4-35B-A3B on the M5 Pro. So are chats with sampling and reasoning:
  about 200 and 100 tok/s with the two models on the M5 Max.
- Text without repeats is read about as fast as `speed.py`'s prompt: 2 to 5% slower on
  the M5 Max, 8% faster at 30K on the M5 Pro.
- On 36 GB about 18 of Qwen4-35B-A3B's 64 requests ran at once, and the others waited.
- With 64 GB, or with 36 GB and less than 22 GiB of free disk, 1.9.1 already held all
  of Qwen4-35B-A3B's experts, so 1.9.2 gains less there, most of it while reading.

## Splash 1.0 launch benchmarks

Measured for Splash 1.0 (September 2026) on an M5 Pro (16-core GPU, 48 GB) with the
Qwen3.8-27B and Qwen3.6-35B-A3B Splash packages: selected SPEED-Bench coding prompts
over HTTP, a 1,024-token output limit, reasoning on (medium for the 27B). In
brackets, against the next-fastest engine we measured. MLX 4-bit models of the same
weights decoded within 0.5% of the packages ([upstream
loading](../dev/benchmarks/upstream-loading.md)).

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) |

Splash 1.0 led on every measure at every prompt length we tested, by 3.8× at four
concurrent 32K requests on the 35B. The [launch post](https://inco.ai/blog/splash/)
has the method and the full comparison.

To measure on your Mac, see [local benchmarks](validate.md#local-benchmarks) and
[speed against other engines](validate.md#speed-against-other-engines).

## GGUF against llama.cpp

We compared Splash with llama.cpp (e6ab7c1, Metal) on the same Unsloth UD-Q4_K_M files.
For accuracy both read the same 16,384 positions of prose, code and chat:

| Same token ranked first | Qwen3.8-27B | Qwen3.6-35B-A3B |
| --- | ---: | ---: |
| Splash and llama.cpp | 99.30–99.45% | 97.83–98.14% |
| llama.cpp on the CPU and on Metal | 97.8% | 96.5–96.9% |
| llama.cpp one token at a time and batched | 99.65–99.75% | 97.95% |

Where they differ, llama.cpp's two best tokens are nearly tied: a median 0.03–0.10
nats apart, against 2.6–2.7 over all positions. Splash's perplexity is 0.1–0.4% (27B)
and 0.1–0.9% (35B) above llama.cpp's; llama.cpp's CPU backend is 1.7–1.8% above its
Metal on the 27B. Splash's figures cover an M5 Pro and an M3 Max with `--kv-format
bf16` and `--disable-ane`; the INT8 cache with bf16 queries (`--activations bf16`)
gives 99.23–99.25% and 97.92–97.94% on the M5 Pro.

Speed, on the launch benchmark's coding prompts, greedy, against llama-server's
default settings, and for the 27B also with the MTP draft Unsloth ships:

| Decode tok/s | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B · Splash | 175 | 209 |
| Qwen3.6-35B-A3B · llama.cpp | 69 | 66 |
| Qwen3.8-27B · Splash | 74 | 92 |
| Qwen3.8-27B · llama.cpp | 16 | 17 |
| Qwen3.8-27B · llama.cpp with MTP | 27 | 20 |

| Prefill tok/s, 2,048 tokens | M5 Pro | M3 Max |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B · Splash | 3,662 | 1,814 |
| Qwen3.6-35B-A3B · llama.cpp | 1,968 | 1,575 |
| Qwen3.8-27B · Splash | 559 | 245 |
| Qwen3.8-27B · llama.cpp | 374 | 193 |

## Smaller GGUFs on 24 GB Macs

Measured on a 24 GB M6 (12-core GPU), with each model's draft:

| Unsloth GGUF | Decode | Context limit |
| --- | ---: | ---: |
| `Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 57–72 tok/s | 1,048,576 tokens |
| `Qwen3.8-27B-GGUF:UD-IQ3_XXS` | 43.5 tok/s | 77,809 tokens (more with `--language-only`) |
| `Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL` | 145 tok/s | 256K tokens |
| `Inkling-2-Mini-GGUF:UD-IQ3_XXS` | 68–79 tok/s | 189,265 tokens (230,225 with `--language-only`) |

- **Qwen4-35B-A3B**, which the app recommends from 24 GB, was measured on short chats
  and gave the first token of an 8K prompt after 3.1 to 3.8 s. Half of its experts and
  its PLE table stay on the SSD, so it writes more slowly than on 36 GB or more. Its
  long requests need 22 GiB of free disk; with 14 GiB, as in most of these runs, the
  limit is 155,633 tokens.
- The others wrote code. Inkling-2-Mini wrote prose at 53 to 59 tok/s and read 2,890
  tokens in 2.6 s, its experts all in memory.
- **For coding agents** serve the 27B with `--language-only`: they need about 100K
  tokens, and at 64K Claude Code, whose own prompt is about 33K, compacted again and
  again and stopped. In 1.9.2 the limit was then 94,193 tokens, and 110,577 with
  `--disable-ane` too; 1.9.3 allows somewhat more.

These models leave other applications little room. A request that cannot get memory
waits, and fails after 30 s with `resource_timeout` only where no earlier request is
at work, which can take many minutes near the context limit. Close memory-heavy
applications, or serve with `--language-only`; `--request-timeout` bounds the wait. A
streaming request gets a keepalive every 2 s meanwhile, another nothing until its
answer, so a client may time out first.

When memory runs short the [SSD cache](server.md#ssd-cache) writes: six clients of
Ternary-Bonsai-2-27B PQ2_0 wrote 26 GB in 30 minutes. `--max-cache-disk-writes 25G` a
day spares the drive of a 256 GB Mac.

[The low-bit GGUF measurements](https://github.com/incoai/splash/pull/160) and [the
Bonsai measurements](https://github.com/incoai/splash/pull/166) have the workloads and
settings.

## Smaller GGUFs on 16 GB Macs

Measured on a 16 GB M4 Mac mini (10-core GPU), each model started as the app starts it,
with four requests, vision and its draft, and other applications closed. The experts a
model does not hold are read from the SSD:

| Unsloth GGUF | Experts held | Chat first token | Decode | Context limit |
| --- | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-GGUF:UD-Q2_K_XL` | 29–39% | 0.9–1.3 s | 31–42 tok/s | 1,048,576 tokens |
| `Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL` | 45% | 0.9 s | 47–48 tok/s | 73,713 tokens |
| `Inkling-2-Mini-GGUF:UD-Q2_K_XL` | 52% | 1.5–2.0 s | 24–32 tok/s | 66,385 tokens |

The last two rows are from an earlier build; a start now holds 54 and 59% of their
experts.

- **Qwen4-35B-A3B** read 3,422 tokens in 6.8 s. It needs 22 GiB of free disk for its
  whole window and was measured with 18, where the limit was 783,328 tokens. Beside
  large programs, after an image or with many cached conversations it holds fewer
  experts and writes more slowly, down to about 20 tok/s.
- **Qwen3.6-35B-A3B** gave the first token of about 4,000 after 6.8 s. The second of two
  requests waited 11 s for memory and ran after the first.
- **Inkling-2-Mini** took 13 to 14 s for the same prompt, and ran two requests together
  at about 15 tok/s each.

The app suggests these files on 16 GB. Larger ones hold too few experts there:
Qwen4-35B-A3B's UD-Q4_K_M starts with 13%, and Inkling-2-Mini's UD-IQ3_XXS holds 37% and
wrote at 16 tok/s. It suggests both from 24 GB, and Inkling-2-Mini's UD-Q4_K_M from
36 GB.
