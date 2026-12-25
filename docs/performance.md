# Performance

[Back to Splash](../README.md#performance)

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

The M5 Max has 32 GPU cores and 36 GB, the M5 Pro 20 and 64 GB, in High Power
Mode. The files are `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` and
`meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K` with their DFlash2 drafts,
under the default options, but for `--max-concurrent-requests 64` at 64 requests
and for the M5 Pro's 4, with `--state-format bf16` for Qwen4-35B-A3B's 64. Every
figure is what [`speed.py`](validate.md#speed-against-other-engines) prints,
greedy and without reasoning: writing, the mean of its 16 SPEED-Bench coding
prompts; reading, the median of its cold long prompts; several requests, all
output tokens over the whole time, prompts included.

- Writing depends on the text. On the M5 Max, Qwen4-35B-A3B edits a given file
  at 657 tok/s, up to 713 in one answer, and Muse Glimmer 1.5 extracts JSON at
  338, against 180 in 1.9.1. Prose is slower: 106 tok/s with Qwen4-35B-A3B on the
  M5 Pro. So are chats with sampling and reasoning: about 200 and 100 tok/s with
  the two models on the M5 Max.
- `speed.py`'s long prompt repeats coding prompts. Text without repeats was read
  about as fast: 2 to 5% slower at 7K and 30K tokens on the M5 Max, 8% faster at
  30K on the M5 Pro.
- Not every one of 64 requests runs at once on 36 GB: memory held about 18 of
  Qwen4-35B-A3B's, and the others waited.
- With 64 GB, or with 36 GB and less than 22 GiB of free disk, which shortens the
  context, 1.9.1 already held all of Qwen4-35B-A3B's experts in memory. There
  1.9.2 gains less on it, most of it while reading.

## Splash 1.0 launch benchmarks

Measured for the Splash 1.0 release (September 2026) on an M5 Pro (16-core
GPU, 48 GB), serving the Qwen3.8-27B and Qwen3.6-35B-A3B Splash packages:
selected SPEED-Bench coding prompts over HTTP, a 1,024-token output limit,
reasoning on (medium for the 27B). The ratio in each cell is against the
next-fastest engine we measured. At the time, the MLX 4-bit models prepared to
the packages' target weights, byte for byte but for the 27B's 48 per-layer GDN
decay vectors, each within a float ULP, and decoded within 0.5% of them on this
M5 Pro ([upstream loading](../dev/benchmarks/upstream-loading.md)). MLX targets
now load into the weight layout of GGUF targets and run on the same kernels,
which [GGUF against llama.cpp](#gguf-against-llamacpp) measures.

| Metric | Qwen3.6-35B-A3B | Qwen3.8-27B |
| --- | ---: | ---: |
| Decode · short prompt | 210 tok/s (1.7×) | 74 tok/s (2.0×) |
| Prefill · 32K prompt | 2,011 tok/s (1.3×) | 363 tok/s (1.2×) |
| Cached time to first token · 32K replay | 123 ms (6.6×) | 282 ms (7.3×) |
| Aggregate decode · 4 concurrent short prompts | 357 tok/s (2.0×) | 170 tok/s (3.9×) |

Splash 1.0 led on every measure at every prompt length we tested, and the lead
grew with load: 3.8× at four concurrent 32K requests on the 35B. The
[launch post](https://inco.ai/blog/splash/) has the method and the full
comparison.

For repeatable measurements on your Mac, see [local benchmarks](validate.md#local-benchmarks);
to time other engines on it the same way, see
[speed against other engines](validate.md#speed-against-other-engines).

## GGUF against llama.cpp

We compared Splash with llama.cpp (e6ab7c1, Metal) on the same Unsloth
UD-Q4_K_M files. For accuracy, both read the same text, 16,384 positions of
prose, code and chat, and at each position we compared the tokens they rank
first:

| Same token ranked first | Qwen3.8-27B | Qwen3.6-35B-A3B |
| --- | ---: | ---: |
| Splash and llama.cpp | 99.30–99.45% | 97.83–98.14% |
| llama.cpp on the CPU and on Metal | 97.8% | 96.5–96.9% |
| llama.cpp one token at a time and batched | 99.65–99.75% | 97.95% |

The positions where they differ are near-ties: there, llama.cpp's two best
tokens are a median 0.03–0.10 nats apart, against 2.6–2.7 nats over all
positions. Splash's perplexity is 0.1–0.4% (27B) and 0.1–0.9% (35B) above
llama.cpp's; llama.cpp's CPU backend is 1.7–1.8% above its Metal on the 27B.
Splash's figures cover an M5 Pro and an M3 Max with `--kv-format bf16` and
`--disable-ane`; the INT8 cache with bf16 queries (`--activations bf16`)
gives 99.23–99.25% and 97.92–97.94% on the M5 Pro.

Speed uses the selected SPEED-Bench coding prompts described above, with
greedy sampling. llama-server runs with its default settings, which do not
speculate, and for the 27B also
with the MTP draft Unsloth ships:

| Decode tok/s | M5 Pro, 20-core GPU | M3 Max, 40-core GPU |
| --- | ---: | ---: |
| Qwen3.6-35B-A3B · Splash | 175 | 209 |
| Qwen3.6-35B-A3B · llama.cpp | 69 | 66 |
| Qwen3.8-27B · Splash | 74 | 92 |
| Qwen3.8-27B · llama.cpp | 16 | 17 |
| Qwen3.8-27B · llama.cpp with MTP | 27 | 20 |

Splash decodes 2.5–3.2× as fast as llama.cpp on the 35B and 4.5–5.3× on
the 27B (2.7–4.6× against its MTP); the ratios are of the unrounded rates.
Prefilling a 2,048-token chunk, it runs at 559 tok/s against 374 on the 27B
and 3,662 against 1,968 on the 35B on the M5 Pro, and at 245 against 193 and
1,814 against 1,575 on the M3 Max.

## Smaller GGUFs on 24 GB Macs

Measured on a 24 GB M6 (12-core GPU), with each model's DFlash2 draft:

| Unsloth GGUF | Decode | Advertised context limit |
| --- | ---: | ---: |
| `Qwen4-35B-A3B-GGUF:UD-Q4_K_M` | 57–72 tok/s | 1,048,576 tokens |
| `Qwen3.8-27B-GGUF:UD-IQ3_XXS` | 43.5 tok/s | 65,521 tokens (94,193 with `--language-only`) |
| `Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL` | 145 tok/s | 256K tokens |
| `Inkling-2-Mini-GGUF:UD-IQ3_XXS` | 68–79 tok/s | 189,265 tokens (230,225 with `--language-only`) |

Qwen4-35B-A3B, which the desktop app recommends from 24 GB Macs up, wrote 16
answers of 256 tokens to short chats, and gave the first token of an 8K prompt
after 3.1 to 3.8 s. Its routed experts, of which the M6 held half, and its
11.5 GB PLE table stream from the SSD (`--expert-memory` and `--ple-memory`
auto), so it decodes more slowly than on a Mac of 36 GB or more. The KV of long
requests goes to the SSD too: with less than 22 GiB of free disk it advertises a
shorter context, 155,633 tokens with 14 GiB, as in most of these runs. Beside
the whole window a start holds 45% of the experts.

The other rows decoded code. Inkling-2-Mini's is four 256-token answers over two
starts, with its vision tower loaded and its experts, 10.0 GiB, all in memory;
prose answers decoded at 53 to 59 tokens a second, and a 2,890-token prompt
prefilled in 2.6 s.

The context column reports capacity, not the prompt length of the decode
measurement. The SSD cache, on by default, sets its state staging aside within
this memory: without it (`--max-cache-disk 0`) the 27B with its vision tower
advertises 4,096 tokens more. Coding agents need about 100K tokens (Claude
Code's own prompt is about 33K, and at 64K it compacted repeatedly and stopped),
so serve the 27B with `--language-only` for them; with `--disable-ane` as well
it advertises 110,577 tokens.

Splash grows into free memory only while macOS reports no memory pressure and
its spare memory, the free, file-backed and purgeable pages and half of what
compressing other applications would free, keeps a reserve of 7% of the Mac's
memory (2 to 7 GiB) and a 1 GiB margin, 3 GiB on these Macs. It gives cached
memory back when that spare memory runs short of the margin, not for macOS's
warning alone, but a request in service still takes the memory it needs within
`--max-memory`, so these models leave other applications little room. A request that cannot get memory waits for it,
and so do the requests of its priority or below that the scheduler would start
after it. While an earlier request is at work, as one prefilling a prompt near
the context limit can be for many minutes, they wait with no time limit; without
one, the request refused memory fails after 30 s with `resource_timeout`: close
memory-heavy applications, or serve with `--language-only`. To bound the wait,
give requests a `timeout`, or serve with `--request-timeout`, which bounds the
long request too. A streaming request receives a keepalive every 2 s while it
waits; a non-streaming one receives nothing until its answer, so a client's
read timeout may end it first.
Critical memory pressure can suspend a long request; the
[SSD cache](server.md#ssd-cache), on by default, keeps its progress and
cached prefixes, and writes whenever memory runs short: serving
Ternary-Bonsai-2-27B PQ2_0 to six clients' mixed traffic for 30 minutes, a
16 GiB SSD cache on the M6 wrote 26 GB, about 50 GB an hour, and read 36 GB.
`--max-cache-disk-writes` sets a write budget to spare the drive, such as
`25G` a day on a 256 GB Mac: once it is spent, the cache writes nothing and
keeps to memory until the budget refills.

See [the low-bit GGUF measurements](https://github.com/incoai/splash/pull/160)
for the workloads, memory pressure, SSD settings and limitations, and
[the Bonsai measurements](https://github.com/incoai/splash/pull/166) for PQ2_0.

## Smaller GGUFs on 16 GB Macs

Measured on a 16 GB M4 Mac mini (10-core GPU), each model started as the
desktop app starts it, with four requests, its vision projector and its
DFlash2 draft, and with the desktop app and other apps closed. Its Metal
budget is 10.84 GiB, so the routed experts a model does not hold stream from
the SSD:

| Unsloth GGUF | Experts held | Chat first token | Decode | Advertised context limit |
| --- | ---: | ---: | ---: | ---: |
| `Qwen4-35B-A3B-GGUF:UD-Q2_K_XL` | 29–39% | 0.9–1.3 s | 31–42 tok/s | 1,048,576 tokens |
| `Qwen3.6-35B-A3B-GGUF:UD-Q2_K_XL` | 45% | 0.9 s | 47–48 tok/s | 73,713 tokens |
| `Inkling-2-Mini-GGUF:UD-Q2_K_XL` | 52% | 1.5–2.0 s | 24–32 tok/s | 66,385 tokens |

The rows of Qwen3.6-35B-A3B and Inkling-2-Mini, and what follows on them, are
from an earlier build. A start now holds 54 and 59% of their experts, as the
vision tower's memory holds experts too until a first image.

Inkling-2-Mini's expert store grew from the table's 52% toward its cap, 61% of
the experts, as memory allowed: to 55% during a first start's requests, and to
60% within a second of the next starts, which decoded at 28 to 32 tokens a second
against the first start's 24. A prompt of about 4,000 tokens had its first
token after 6.8 s on Qwen3.6-35B-A3B and 13 to 14 s on Inkling-2-Mini. Of two
requests at once, Qwen3.6-35B-A3B's second waited 11 s for memory macOS had to
spare and ran after the first, while Inkling-2-Mini's ran together at about 15
tokens a second each. Inkling-2-Mini's UD-IQ3_XXS holds 37% of its experts
there and decoded at 16 tokens a second, so the desktop app suggests
UD-Q2_K_XL on 16 GB Macs and UD-IQ3_XXS from 24 GB, below the 36 GB from which
it suggests UD-Q4_K_M.

Qwen4-35B-A3B also streams its per-layer embedding table, of which 10.7 GiB
stays on the SSD, and serves its whole window, a request's KV past 253,937
tokens spilling to the SSD. As on 24 GB, that takes 22 GiB of free disk; its row
was measured with 18, where it advertised 783,328. A prompt of 3,422 tokens had
its first token after 6.8 s. Its expert store starts beside the floors of a
request that fills the window, with a quarter of the experts, and grows into
them while macOS has the memory to spare and neither requests nor cached
conversations need it. Beside large programs, after a first image or once cached
conversations fill that memory it holds fewer experts and decodes more slowly,
down to about 20 tokens a second. UD-Q4_K_M starts there with 13% of its
experts, so the desktop app suggests UD-Q2_K_XL on 16 GB Macs and UD-Q4_K_M from
24 GB.
