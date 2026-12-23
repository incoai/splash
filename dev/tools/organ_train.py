"""Train a CORTEX organ for Gemma 4 (docs/organs.md): dump the hidden rows of
prompts through a running server, train a small gated write on them, report how
it does on held-out prompts, and save the file `splash serve --organ` loads.

    python3 dev/tools/organ_train.py dump  EXAMPLES.jsonl --shards DIR --url http://127.0.0.1:8000
    python3 dev/tools/organ_train.py train EXAMPLES.jsonl --shards DIR --model CHECKPOINT --out DIR/cortex-NAME

An example is one JSON line, all of it token ids:

    {"id": "a1", "split": "train", "tokens": [...], "at": 812, "right": 9071, "wrong": 1234}

`tokens` is a whole prompt with the right continuation in it, `at` the position
whose next token is the decision (tokens[at + 1] == right), `wrong` the token
the model writes there today. Every other position of the prompt is one the
organ must leave alone. `split` is train or held. `first` (0 without it) is the
first position to keep: a row takes 5.6 KB, so a long prompt wants a window.

Needs numpy and mlx (`pip install mlx`), and one Apple GPU while it trains.
"""

import argparse
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EMBEDDING = "language_model.model.embed_tokens"
# What a run must hold on its held-out prompts before it is worth serving.
MAX_FIRED, MAX_CHANGED, MAX_HARMED = 0.02, 0.002, 0.005


def log(**values):
    print(" ".join(f"{key}={value}" for key, value in values.items()), flush=True)


def read_examples(path):
    examples, ids = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        example = json.loads(line)
        tokens, at = example["tokens"], example["at"]
        where = f"{path}:{number}"
        if not re.fullmatch(r"[A-Za-z0-9._-]+", example["id"]) or example["id"] in ids:
            raise ValueError(f"{where}: id must be a file name of its own")
        if example["split"] not in ("train", "held"):
            raise ValueError(f"{where}: split must be train or held")
        if not 0 <= at < len(tokens) - 1 or tokens[at + 1] != example["right"]:
            raise ValueError(f"{where}: tokens[at + 1] must be the right token")
        if not 0 <= example.setdefault("first", 0) <= at:
            raise ValueError(f"{where}: first must be from 0 to at")
        if example["right"] == example["wrong"]:
            raise ValueError(f"{where}: right and wrong are the same token")
        ids.add(example["id"])
        examples.append(example)
    return examples


def dump(args):
    """Each example's hidden rows into DIR/<id>.mtpd (ec_dump, hidden rows
    alone). The server writes the file, so DIR is on the server's machine."""
    from dev.tools.mtp_shard import MtpShard

    shards = Path(args.shards).resolve()
    shards.mkdir(parents=True, exist_ok=True)
    examples = read_examples(args.examples)
    for done, example in enumerate(examples, 1):
        path = shards / f"{example['id']}.mtpd"
        if not path.exists():
            positions = list(range(example["first"], len(example["tokens"])))
            body = {
                "model": args.served_model,
                "prompt": example["tokens"],
                "max_tokens": 1,
                "ec_dump": {"path": str(path), "positions": positions},
            }
            headers = {"Content-Type": "application/json"}
            if args.api_key:
                headers["Authorization"] = f"Bearer {args.api_key}"
            request = urllib.request.Request(
                args.url.rstrip("/") + "/v1/completions",
                json.dumps(body).encode(),
                headers,
            )
            urllib.request.urlopen(request, timeout=1800).read()
        if not MtpShard.open(path).complete:
            raise SystemExit(f"{path} is not complete: delete it and run dump again")
        log(event="dump", done=done, total=len(examples), id=example["id"])


class Head:
    """The model's logits of final-normed rows: its tied token table, as the
    checkpoint quantizes it, then its soft cap."""

    def __init__(self, weight, scales=None, biases=None, bits=0, group=0, cap=None):
        self.weight, self.scales, self.biases = weight, scales, biases
        self.bits, self.group, self.cap = bits, group, cap
        self.vocabulary = weight.shape[0]

    @classmethod
    def load(cls, model):
        import mlx.core as mx

        model = Path(model)
        config = json.loads((model / "config.json").read_text())
        index = model / "model.safetensors.index.json"
        names = [f"{EMBEDDING}.{part}" for part in ("weight", "scales", "biases")]
        if index.exists():
            files = json.loads(index.read_text())["weight_map"]
        else:
            files = dict.fromkeys(names, "model.safetensors")
        tensors = [mx.load(str(model / files[name]))[name] for name in names]
        plan = config["quantization"]
        plan = plan.get(EMBEDDING, plan)
        cap = config["text_config"].get("final_logit_softcapping")
        return cls(*tensors, plan["bits"], plan["group_size"], cap)

    def __call__(self, hidden):
        import mlx.core as mx

        if self.scales is None:
            logits = hidden @ self.weight.T
        else:
            logits = mx.quantized_matmul(
                hidden,
                self.weight,
                self.scales,
                self.biases,
                transpose=True,
                group_size=self.group,
                bits=self.bits,
            )
        return self.cap * mx.tanh(logits / self.cap) if self.cap else logits


def scores(organ, hidden, tokens):
    """z: the organ writes where one of a row's scores is above zero
    (runtime/metal/kernels/shared/organ.metal)."""
    import mlx.core as mx

    if "mu" in organ:
        read = (hidden - organ["mu"]) / organ["sd"]
    else:
        read = hidden * mx.rsqrt(mx.mean(hidden * hidden, -1, keepdims=True) + 1e-6)
    z = read @ organ["A"] + organ["b"]
    return z + organ["E_vocab"][tokens] if "E_vocab" in organ else z


def apply(organ, hidden, tokens):
    import mlx.core as mx

    return hidden + mx.maximum(scores(organ, hidden, tokens), 0) @ organ["B"]


def window(example, hidden):
    """An example's kept rows: each one's hidden values, its own token, the
    token after it (-1 at the prompt's end), and which row decides."""
    import numpy as np

    first = example["first"]
    tokens = np.asarray(example["tokens"], np.int32)
    if len(hidden) != len(tokens) - first:
        raise ValueError(f"{example['id']}: {len(hidden)} rows of {len(tokens) - first}")
    return {
        "split": example["split"],
        "hidden": hidden,
        "tokens": tokens[first:],
        "next": np.append(tokens[first + 1 :], -1),
        "at": example["at"] - first,
        "right": example["right"],
        "wrong": example["wrong"],
    }


def load_rows(examples, shards):
    from dev.tools.mtp_shard import MtpShard

    rows = []
    for example in examples:
        shard = MtpShard.open(Path(shards) / f"{example['id']}.mtpd")
        listed = list(range(example["first"], len(example["tokens"])))
        if (
            not shard.complete
            or shard.header["tokens"] != example["tokens"]
            or shard.header.get("at") != listed
        ):
            raise ValueError(f"{example['id']}: its shard is of another prompt or window")
        rows.append(window(example, shard.array("hidden")))
    return rows


def fit(rows, head, args):
    """The organ's tensors. Its loss: the right token's cross entropy at each
    decision and a margin over the wrong one, and a hinge that holds every
    score of every other row below zero by `gate_margin`."""
    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np

    rng = np.random.default_rng(args.seed)
    train = [row for row in rows if row["split"] == "train"]
    if not train:
        raise ValueError("no example has split train")
    decision, decision_token, right, wrong = [], [], [], []
    other, other_token = [], []
    for row in train:
        at, tokens, hidden = row["at"], row["tokens"], row["hidden"]
        pair = (row["right"], row["wrong"])
        # The control: a decision learned from swapped pairs is no decision.
        if args.sham and rng.random() < 0.5:
            pair = pair[::-1]
        decision.append(hidden[at])
        decision_token.append(tokens[at])
        right.append(pair[0])
        wrong.append(pair[1])
        rest = np.arange(len(tokens)) != at
        other.append(hidden[rest])
        other_token.append(tokens[rest])
    decision, other = mx.array(np.stack(decision)), mx.array(np.concatenate(other))
    decision_token = mx.array(np.asarray(decision_token, np.int32))
    other_token = mx.array(np.concatenate(other_token))
    right, wrong = (mx.array(np.asarray(v, np.int32)) for v in (right, wrong))

    width = decision.shape[1]
    start = rng.normal(0, 1 / math.sqrt(width), (width, args.rank))
    organ = {
        "A": mx.array(start.astype(np.float32)),
        "b": mx.zeros((args.rank,)),
        "B": mx.zeros((args.rank, width)),
    }
    if args.token_gate:
        organ["E_vocab"] = mx.zeros((head.vocabulary, args.rank))
    fixed = {"mu": mx.mean(other, 0), "sd": mx.sqrt(mx.var(other, 0)) + 1e-3}

    def loss(organ, i, j):
        organ = {**organ, **fixed}
        logits = head(apply(organ, decision[i], decision_token[i]))
        take = lambda token: mx.take_along_axis(logits, token[:, None], -1)[:, 0]
        entropy = mx.mean(mx.logsumexp(logits, -1) - take(right[i]))
        short = mx.mean(mx.maximum(args.margin - (take(right[i]) - take(wrong[i])), 0))
        open_ = scores(organ, other[j], other_token[j]) + args.gate_margin
        return entropy + short + args.gate_weight * mx.mean(mx.maximum(open_, 0))

    optimizer = optim.Adam(learning_rate=args.learning_rate)
    step_of = mx.value_and_grad(loss)
    started = time.monotonic()
    for step in range(1, args.steps + 1):
        i = mx.array(rng.integers(0, decision.shape[0], args.batch))
        j = mx.array(rng.integers(0, other.shape[0], 8 * args.batch))
        value, gradient = step_of(organ, i, j)
        optimizer.update(organ, gradient)
        mx.eval(organ, optimizer.state)
        if step == 1 or step % max(1, args.steps // 10) == 0:
            seconds = round(time.monotonic() - started, 1)
            log(event="train", step=step, of=args.steps, loss=round(value.item(), 4), s=seconds)
    return {**organ, **fixed}


def measure(rows, organ, head, split):
    """Over a split: how often the right token beats the wrong one and is the
    model's first choice, without the organ and with it; and, of the other
    rows, the shares it fires in, changes the first choice of, and changes
    where that choice was the prompt's own next token (harmed)."""
    import mlx.core as mx
    import numpy as np

    result = dict.fromkeys(
        ("base_pair", "organ_pair", "base_top1", "organ_top1", "fired", "changed", "harmed"), 0
    )
    decisions = others = 0
    for row in rows:
        if row["split"] != split:
            continue
        at, right, wrong = row["at"], row["right"], row["wrong"]
        hidden, ids = mx.array(row["hidden"]), mx.array(row["tokens"])
        decisions += 1
        others += len(ids) - 1
        one, token = hidden[at : at + 1], ids[at : at + 1]
        for name, logits in (("base", head(one)[0]), ("organ", head(apply(organ, one, token))[0])):
            result[f"{name}_pair"] += (logits[right] > logits[wrong]).item()
            result[f"{name}_top1"] += mx.argmax(logits).item() == right
        fired = np.array(mx.any(scores(organ, hidden, ids) > 0, -1))
        fired[at] = False
        where = np.nonzero(fired)[0]
        result["fired"] += len(where)
        for first in range(0, len(where), 256):
            some = where[first : first + 256]
            index = mx.array(some)
            before = np.array(mx.argmax(head(hidden[index]), -1))
            after = np.array(mx.argmax(head(apply(organ, hidden[index], ids[index])), -1))
            result["changed"] += int((before != after).sum())
            result["harmed"] += int(((before != after) & (before == row["next"][some])).sum())
    for name in result:
        of = others if name in ("fired", "changed", "harmed") else decisions
        result[name] = round(result[name] / max(of, 1), 5)
    return {"decisions": decisions, "other_rows": others, **result}


def verdict(held):
    """What stops a run, empty when nothing does."""
    if not held["decisions"]:
        return ["no held-out example"]
    bounds = (("fired", MAX_FIRED), ("changed", MAX_CHANGED), ("harmed", MAX_HARMED))
    stops = [f"{name} {held[name]} > {bound}" for name, bound in bounds if held[name] > bound]
    if held["organ_pair"] <= held["base_pair"]:
        stops.append("the right token wins no more often than without the organ")
    return stops


def train(args):
    import mlx.core as mx

    out = Path(args.out)
    if not out.name.startswith("cortex-"):
        raise SystemExit("--out must be a directory named cortex-<run>")
    if not 1 <= args.rank <= 64:
        raise SystemExit("--rank must be 1 to 64, what the engine serves")
    rows = load_rows(read_examples(args.examples), args.shards)
    head = Head.load(args.model)
    organ = fit(rows, head, args)
    report = {split: measure(rows, organ, head, split) for split in ("train", "held")}
    stops = verdict(report["held"])
    for split, values in report.items():
        log(event="result", split=split, **values)
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "organ.safetensors"), organ)
    settings = {k: v for k, v in vars(args).items() if isinstance(v, (int, float, bool))}
    (out / "organ.json").write_text(
        json.dumps({"settings": settings, "report": report, "stops": stops}, indent=1) + "\n"
    )
    log(event="verdict", serve="yes" if not stops else "no", stops="; ".join(stops) or "none")
    return 0 if not stops else 1


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("dump", help="write each example's hidden rows through a server")
    one.add_argument("examples")
    one.add_argument("--shards", required=True)
    one.add_argument("--url", default="http://127.0.0.1:8000")
    one.add_argument("--served-model", default="local", help="the model name the server answers to")
    one.add_argument("--api-key", default="")
    two = commands.add_parser("train", help="train on the dumped rows and save the organ")
    two.add_argument("examples")
    two.add_argument("--shards", required=True)
    two.add_argument("--model", required=True, help="the MLX checkpoint the server ran")
    two.add_argument("--out", required=True, help="a directory named cortex-<run>")
    two.add_argument("--rank", type=int, default=4)
    two.add_argument("--steps", type=int, default=1500)
    two.add_argument("--batch", type=int, default=32)
    two.add_argument("--learning-rate", type=float, default=1e-3)
    two.add_argument("--margin", type=float, default=2.0)
    two.add_argument("--gate-weight", type=float, default=200.0)
    two.add_argument("--gate-margin", type=float, default=2.0)
    two.add_argument("--token-gate", action="store_true", help="learn a gate bias per input token")
    two.add_argument("--seed", type=int, default=0)
    two.add_argument("--sham", action="store_true", help="the control: swap right and wrong in half")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    return dump(args) if args.command == "dump" else train(args)


if __name__ == "__main__":
    sys.exit(main())
