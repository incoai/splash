# Clef-2 decision API

`./splash serve-clef` serves Cloudflare's original Clef-2 model with its
matching joint head. It is a decision-only `/v1/systemone` server, not a chat
or text-generation server. Use the original multimodal checkpoint and matching head
from the same revision; do not use an adapter or a chat checkpoint.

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
