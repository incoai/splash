# Image

`splash serve --model MiniMaxAI/MiniMax-H3-Image` serves MiniMax-H3-Image, a
text to image model, as its own instance, as the [video model](video.md) is
served: its server answers
[OpenAI's image API](https://platform.openai.com/docs/api-reference/images)
and no language or video model's routes, which answer 404. It runs on the
video engine's operators in an engine process of its own
(`runtime/video/image`), and needs an Apple10 GPU (M5) or later.

## Image API

| Route | Answer |
| --- | --- |
| `POST /v1/images/generations` | the image, a base64 PNG |
| `POST /v1/images/edits` | 404: the model does not edit images yet; it generates them at `/v1/images/generations` |
| `POST /v1/images/variations` | 404: the model does not make image variations yet; it generates images at `/v1/images/generations` |

`POST /v1/images/generations` takes JSON (a multipart body is a 415) with
`prompt`, `model`, and:

- `size`: `WIDTHxHEIGHT` in pixels, each side 32 to 8192 and the aspect
  1:3 to 3:1, or `auto`; `2048x2048` by default.
- `min_generation_area`: an integer from 1,024 to 16,777,216, 4,194,304 (4 MP)
  by default. The image is drawn on a canvas of at least this many pixels at
  the size's aspect, each side a multiple of 32 (the official
  `get_image_canvas_size`), and scaled to `size` with LANCZOS. So a size
  below 4 MP is drawn at about 4 MP and scaled down, and takes that time;
  lower `min_generation_area` to the size's own area to draw it as it is. A
  canvas holds at most 20,000,000 pixels: a size whose canvas would hold more
  is refused, and the refusal names the largest square size that fits,
  `4448x4448`.
- `seed`: 0 to 4,294,967,295, 0 by default. A seed gives the same noise as
  `torch.randn` of a CPU generator of that seed, so the same request gives
  the same picture.
- `steps` or `num_inference_steps`: 6, the model's six steps, each with its
  own output head. `guidance_scale` 1, `n` 1, `response_format` `b64_json`,
  `output_format` `png`, `quality`, `background` and `moderation` `auto`,
  `stream` false and `output_compression` 100 are taken as no-ops; any other
  value is a 400 that names the value served. `user` and
  `safety_identifier` are taken and ignored.
- The prompt is taken as sent, each CRLF made LF, without a template; more
  than 4,096 tokens of text is a 400 that names the limit. The model takes no
  image inputs yet: `image` and `mask` are refused, as is any field it does
  not know.

The answer has OpenAI's `created`, `data` (one `b64_json`) and
`output_format`, and Splash's `size`, `model`, `seed`, `canvas` and `phases`
(each phase's seconds and the engine's peak footprint). The server runs one
image at a time; up to four more wait, and a fifth is `image_queue_full`
(503). A client that disconnects cancels its request, queued or running.

`splash generate --model MiniMaxAI/MiniMax-H3-Image --prompt "..." --out
image.png [--size WIDTHxHEIGHT] [--seed N] [--min-generation-area N]` writes
one PNG. With a `splash serve` of the image model running on its `--port`, it
is a request of that server; without one, it runs the image on its own engine
(`server/image_generation.py`). A `--size` or `--min-generation-area` the
server would refuse is refused before anything is installed.

## Chips

What was run on the image commit's engine.

| Chip | What was run |
| --- | --- |
| M5 Pro | sizes 512 to 4448 square and the aspects 4:3, 3:4, 3:2, 2:3, 16:9, 9:16, 21:9 and 3:1; the engine's peak memory from about 4.4 GB to 6.0 GB |
| M6 | 1024x1024 and 2048x2048 |
| M4 and earlier | refused at start: "the image engine runs on an Apple10 GPU (M5) or later" |
