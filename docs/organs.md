# CORTEX organs

An organ is a small trained module that corrects one habit of a model without
changing its weights. It reads the model's final hidden row, stays silent
almost everywhere, and where it recognizes its case it nudges the row before
the vocabulary head. At rank 4 on Gemma 4 26B-A4B it has 22,532 values, or
1.07 million with a token gate.

Organs are experimental, off by default, and **lossy** by design: they exist to
change answers. Splash serves them for Gemma 4 MLX checkpoints and ships none:
an organ is only as good as the examples it was trained on.

The idea and the name come from
[CORTEX](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition) by
James Paul Jackson (MIT licence), which grafts gated modules onto frozen
models. The code here is Splash's own. It uses a hard threshold gate, so a row
the organ does not fire in stays the same bit for bit.

## What it computes

For a row `h` after the final norm, with rank `r` (4 is a good start):

```
x  = (h - mu) / sd            # or h / rms(h) in a file without mu and sd
z  = x A + b + E_vocab[token] # E_vocab, the token gate, is optional
h' = h + relu(z) B            # untouched where every z <= 0
```

`token` is the row's own input token. Up to 8 organs load at once. Each reads
the same `h`, and their writes add. The kernel is
`runtime/metal/kernels/shared/organ.metal`.

## Use one

```sh
splash serve --model OWNER/GEMMA-4-MLX --organ ~/organs/cortex-paths/organ.safetensors
```

- `--organ FILE` applies an organ. Repeat it for several.
- `--organ-observe FILE` only counts where the organ would fire. Answers do not
  change. Start here: run your real traffic for a day and look at the counts.

`GET /status` then has an `organs` object: `positions_seen`, `positions_fired`
and `requests_with_fire`, in total and for each file under `loaded`. An organ
that fires in more than about 2 % of positions is not selective enough.

An organ runs after the cached state is made, so the prefix cache stays valid
when you add, change or remove one. The drafter does not know about organs: the
model verifies its drafts with the organ applied, so an organ can cost some
draft acceptance but never correctness of the verification.

## Train one

You need numpy, MLX (`pip install mlx`) and an Apple GPU. Our own run of 393
decisions took about five minutes on an M3 Pro.

### 1. Collect decisions

Find places where the model picks the wrong token and you know the right one.
Good sources are your own sessions: a tool call that failed, followed by the
corrected call. The decision is the first token where the two differ.

Write one JSON line per decision, everything as token ids of the model's own
tokenizer:

```json
{"id": "a1", "split": "train", "tokens": [2, 105, 9731], "first": 0, "at": 1, "right": 9731, "wrong": 1234}
```

- `tokens`: the whole prompt as the server renders it, with the **right**
  continuation in it.
- `at`: the position whose next token is the decision, so
  `tokens[at + 1] == right`.
- `wrong`: what the model writes there today.
- `first`: the first position to keep. A row takes 5.6 KB, so keep a window of
  a few hundred positions before the decision.
- `split`: `train` or `held`. Split by session or by date, never at random:
  neighbouring decisions of one session are nearly copies.

A few hundred decisions of one kind work better than a few of many kinds.

### 2. Dump the hidden rows

The rows must come from the engine that will serve the organ, with the same
options:

```sh
splash serve --model OWNER/GEMMA-4-MLX --port 8000
python3 dev/tools/organ_train.py dump decisions.jsonl --shards ~/organs/rows
```

`dump` sends each prompt to `/v1/completions` with Splash's `ec_dump` option.
The server writes the rows to the folder itself, so run both on one machine.
These requests neither read nor write the prefix cache. The rows are derived
from your prompts, and each file holds the prompt's token ids: treat the folder
as you treat the sessions.

### 3. Train

```sh
python3 dev/tools/organ_train.py train decisions.jsonl --shards ~/organs/rows \
  --model /path/to/the/mlx/checkpoint --out ~/organs/cortex-paths --token-gate
```

It writes `organ.safetensors`, `organ.json` with the numbers, and a verdict on
the held-out decisions:

| Number | Meaning | Stops the run |
|---|---|---|
| `organ_pair` against `base_pair` | how often the right token beats the wrong one | no better than without the organ |
| `fired` | other rows it writes to | above 2 % |
| `changed` | other rows whose first choice it changes | above 0.2 % |
| `harmed` | of those, rows where the model was right | above 0.5 % |

`--token-gate` lets the gate depend on the row's input token. It adds one value
a rank for each vocabulary entry and made our organs more selective.

### 4. Check it is real

- Train with three `--seed` values. They should agree.
- Train once with `--sham`, which swaps right and wrong in half of the
  decisions. If the sham organ does nearly as well on held-out decisions, the
  real one learned a side effect, not your decision.
- Serve it with `--organ-observe` first and compare the live fire rate with
  `fired`.
- Replay whole turns of real sessions with it applied, before real use.

The last step matters most. See the next section.

## What we measured

One organ (rank 4, token gate, 393 training decisions about tool-call paths and
arguments) on Gemma 4 26B-A4B 3-bit, 187 held-out decisions. It came from the
private trainer `organ_train.py` was rewritten from, whose loss also held the
tokens of correct tool calls, and we later shut its gate after two input tokens
where it did harm. `organ_train.py` itself has been run on synthetic rows only (`test_organ_train.py`), not yet on
a real model:

| | without | with the organ |
|---|---|---|
| right token beats the wrong one | 2.1 % | 32.6 % |
| right token is the first choice | 1.1 % | 29.9 % |
| other rows it fires in | | 1.1 % |
| other rows whose first choice changes | | 0.16 % |

It has served two tool-calling agent loops since December 2026, firing in about
0.2 % of positions.

What we have **not** shown is a gain in the finished work. Failure rates of the
loops with and without the organ, compared on matching hours of different days,
stayed within noise. A side-by-side live test has not been run.

Two earlier organs passed every token-level check above and still broke the
loops within an hour. One wrote `tool.py/log` for `tool.py log`. The other kept
repeating the same command. Token-level numbers do not see a small shift that
feeds itself over many turns. Watch for repeated commands and malformed names
after you apply an organ, and keep a way to switch it off.

## Limits

- Gemma 4 MLX checkpoints only. Another family needs its own call at its final
  norm.
- Rank up to 64, hidden width up to 4,096, 8 organs.
- An organ belongs to one checkpoint. Retrain it for another quantization.
