# Clef-2 decision API

`./splash serve-clef` serves Cloudflare's original Clef-2 model with its
matching joint head on `/v1/systemone`. It is a decision-only server, not a
chat or text-generation server. Use the original multimodal checkpoint and
matching head from the same revision; do not use an adapter or a chat
checkpoint.

With `SPLASH_CLEF_POINTER_HEAD` set (below), the same server also serves
literal extraction on `/v1/clairic` from the same prefill. Without it, the
route is absent and decisions are unchanged.

## Prepare the environment and checkpoint

On Apple Silicon, Splash runs `Cloudflare/clef-2` directly on its native Metal
Qwen4 engine and native C++/Accelerate joint head (`build/splash serve-clef`),
with no separate PyTorch or `transformers` environment required:

```sh
make
```

Allow at least 107 GiB of free disk space for the original BF16 checkpoint, then
download the exact revision:

```sh
.venv/bin/hf download Cloudflare/clef-2 \
  --revision 0fe0dd34811ce7402715d7f37ea48ae3147394df \
  --exclude '*.py' \
  --local-dir clef-2
```

If you want to run the portable CPU fallback (for example on Linux or without
Metal), create a separate Python 3.12 worker environment:

```sh
python3.12 -m venv .venv-clef
.venv-clef/bin/python -m pip install -r runtime/clef/requirements.txt
```

## Start the server

```text
./splash serve-clef --checkpoint DIR [--device auto|metal|cpu|mps] [--expert-memory SIZE] [--ple-memory SIZE] [--worker-python PATH] [--port PORT] [--api-key KEY]
```

On Apple Silicon (native Metal, default `--device auto`):

```sh
./splash serve-clef --checkpoint "$PWD/clef-2"
```

The native Metal runner loads the original BF16 weights directly, streams the
38 GiB PLE n-gram table on demand (`--ple-memory`,
default 512M cache), and keeps routed MoE experts inside a bounded GPU cache
(`--expert-memory`, default 1/8 of host memory clamped to 4G–16G, or `off`
to hold all experts resident).

Portable CPU fallback:

```sh
./splash serve-clef \
  --checkpoint "$PWD/clef-2" \
  --device cpu \
  --worker-python "$PWD/.venv-clef/bin/python"
```

The server binds to `127.0.0.1` only; there is no host override. `--api-key`
adds bearer-token or `x-api-key` authentication without changing that
loopback-only binding. A System One record accepts at most 16,384 input tokens.

## Images

The native Metal backend uses the checkpoint's Qwen vision tower. Add an
`images` array of base64 data URLs (`data:image/png;base64,...`) or objects
with `mediaType` and `base64` to the same request as `state` and `questions`.
Images appear in array order after the state. Each resized 32 by 32 pixel
region contributes one token, plus two boundary tokens per image. Images,
state and schema must fit together in 16,384 tokens. The server rejects
oversized records instead of removing images. Check `vision` and
`input_modalities` in `/v1/models` before using images. The portable Python
worker accepts only text and JSON. Neither backend accepts video.

## Health

After the server starts, its health endpoint returns:

```sh
curl http://127.0.0.1:8000/health
```

```json
{"status":"ok"}
```

Replace `8000` with the value passed to `--port`.

## Optional literal extraction (Metal)

Set `SPLASH_CLEF_POINTER_HEAD` to a trained pointer-head `.npz` before
starting `serve-clef` with the native Metal worker. The head shares the
checkpoint, worker and single request slot with decisions; no chat decoder
runs, and `/v1/systemone` requests and responses are unchanged. Without the
variable the server is decision-only and `/v1/clairic` is absent. The
fallback Python worker cannot run a head: starting it with the variable set
fails instead of silently serving decisions only. A missing, corrupt or
incompatible head file also fails startup, with the path in the error. This
is an experimental local model, not Cloudflare Clairic.

Download the v2 50k head at
[revision `ef429083eb5f81d6401a4e9ecb6a21b18d72b414`](https://huggingface.co/audreyt/clef-2-pointer/tree/ef429083eb5f81d6401a4e9ecb6a21b18d72b414)
and check its checksum:

```sh
.venv/bin/hf download audreyt/clef-2-pointer \
  --revision ef429083eb5f81d6401a4e9ecb6a21b18d72b414 \
  --local-dir clef-2-pointer
shasum -a 256 clef-2-pointer/clef-pointer-v2-50k.npz
```

```text
377c550a2327c8d723eef3076d09dab9dd51ae63804bf9975ea2f3f39d58e3b1  clef-pointer-v2-50k.npz
```

```sh
SPLASH_CLEF_POINTER_HEAD="$PWD/clef-2-pointer/clef-pointer-v2-50k.npz" \
  ./splash serve-clef --checkpoint "$PWD/clef-2" --device metal
```

Check `data[0].extraction.head` in `GET /v1/models` (`pointer-v2` for the
head above); there is no `extraction` key without the variable.

```sh
curl http://127.0.0.1:8000/v1/clairic -H 'Content-Type: application/json' -d '{
  "model":"clairic", "state":"Rosa Lee runs the tour. Departure at 09:30.",
  "fields":{"lead":{"type":"text","instructions":"Who runs the tour?"},
            "departure":{"type":"time","instructions":"When is departure?"}}
}'
```

The state is read once. Four query positions per field are compared to the
source keys at each full-attention layer. A small trained network reads
these affinities, token shape and question-word overlap to score the start,
end and presence of each answer. `pointer-v1` uses separate boundary
scores. `pointer-v2` scores the entire interval and null together, for
answers of 1–32 units (Latin words, runs of digits or individual
graphemes). Neither sends candidate values or position labels through the
decision API.

Text answers include a half-open Python Unicode `span`. A `number`, `date`
or `time` must point to a literal; the response contains its `source_span`
and a normalized value. Dates require a year (ISO, Chinese or English
month names), times use a 24-hour clock, and numbers use decimal digits.
With `p_null` at or above `null_threshold` (default 0.5), `value` is null
and `guess` can retain the proposed value, with no span. In v1, `confidence`
is the lowest of the presence and two boundary probabilities. In v2 it is
the selected span or null probability under the joint distribution.
Temperatures were fitted to synthetic validation documents. Verify on the
intended domain before relying on them.

This subset accepts up to 32 fields, 131,072 source characters, 16,384
total tokens and 32,768 source tokens times fields, with field instructions
up to 4,096 characters. It does not perform arithmetic, unit conversion,
relative dates, lists, forecasts, duration extraction or OCR. Unsupported
requests return 400 rather than silently discarding evidence. Images
remain available for decisions on `/v1/systemone`. Use
`options.return_state_text` to echo the original text.

## Submit a System One decision

Send decisions to `POST /v1/systemone`. This Paris request uses the `noul` and
`choice` forms:

```sh
curl http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": "Paris is in France.",
    "questions": {
      "fact": {
        "type": "noul",
        "instructions": "Is Paris in France?"
      },
      "country": {
        "type": "choice",
        "instructions": "Which country contains Paris?",
        "criteria": {
          "fr": "France",
          "de": "Germany"
        }
      }
    }
  }'
```

When the server uses `--api-key KEY`, add
`-H 'Authorization: Bearer KEY'` to that request. Example response (rounded):

```json
{
  "model": "Cloudflare/clef-2",
  "answers": {
    "fact": {
      "type": "noul",
      "noul": 0.99688
    },
    "country": {
      "type": "choice",
      "choice": "fr",
      "probabilities": {
        "fr": 0.999,
        "de": 0.001
      },
      "confidence": 0.98855
    }
  },
  "usage": {
    "input_tokens": 209,
    "output_tokens": 0
  }
}
```

`confidence` describes the concentration of the option distribution. Use
`probabilities` for the model's estimate for each label. All questions
share one forward pass. If the worker is busy, another decision request
receives HTTP 529. Chat and generation routes are unavailable in this mode.
