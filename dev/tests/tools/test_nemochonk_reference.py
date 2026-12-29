"""The NemoChonk reference forward against a float64 forward from the model's definition,
over a GGUF written from its checkpoint's weights as the converter writes it."""

import contextlib
import io
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import gguf
import numpy as np

from dev.tests import fixture_files
from dev.tools import nemochonk_reference as reference

F32 = gguf.GGMLQuantizationType.F32

# A geometry no release has: "M" a delta product, "*" attention, "-" a dense FFN, "E" a
# mixture.
BLOCKS = ("M-", "ME", "*E", "M", "*")
HIDDEN, VOCABULARY, STREAMS = 32, 19, 3
HEADS, KEY, VALUE, TAPS, UPDATES = 2, 6, 16, 4, 3
QUERY_HEADS, HEAD_DIM = 3, 128
INDEX_HEADS, INDEX_DIM, SELECTED = 2, 128, 4
DENSE, EXPERTS, PER_TOKEN, LATENT, WIDTH, SCALE = 64, 7, 3, 32, 96, 1.75
# Large enough to count in every norm.
NORM_EPS, INDEX_EPS = float(np.float32(0.02)), float(np.float32(0.01))
TOKENS = np.array([3, 17, 0, 5, 5, 11, 9, 1, 14, 7, 7, 2])
# E4M3's values from 0 up, by code: below 2^-6 a step of 2^-9, then eight a power of two.
E4M3 = np.array(
    [i / 512 for i in range(8)]
    + [(8 + i) / 8 * 2.0**e for e in range(-6, 9) for i in range(8)][:-1]
)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rms(x, weight, eps=NORM_EPS):
    return x / math.sqrt(np.mean(x * x) + eps) * weight


def fp8(x, block):
    rounded = []
    for part in x.reshape(-1, block):
        scale = 2.0**-40
        while np.abs(part).max() > E4M3[-1] * scale:
            scale *= 2
        for value in part:
            distance = np.abs(abs(value) / scale - E4M3)
            near = np.flatnonzero(distance == distance.min())
            code = next((at for at in near if at % 2 == 0), near[0])
            rounded.append(math.copysign(E4M3[code] * scale, value))
    return np.array(rounded)


def activation(x):
    return np.maximum(16 * np.tanh(x / 16), 0) ** 2


class Checkpoint:
    """Random weights as Mistral's checkpoint holds them: a head's updates side by side,
    the streams' factors as logits, the decay as A_log."""

    def __init__(self, seed=3):
        self.rng = np.random.default_rng(seed)
        self.weights, self.tensors = {}, []

        for name, shape in (
            ("token_embd", (VOCABULARY, HIDDEN)),
            ("output", (VOCABULARY, HIDDEN)),
            ("output_norm", (HIDDEN,)),
        ):
            self.add(f"{name}.weight", shape)
        self.factors("hc_head_read", sigmoid)
        for index, kinds in enumerate(BLOCKS):
            self.block(f"blk.{index}", kinds)

    def add(self, name, shape, stored=lambda values: values, scale=1.0):
        values = self.rng.standard_normal(shape) * scale
        if len(shape) > 1 and scale == 1.0:
            values /= math.sqrt(shape[-1])
        values = values.astype(np.float32).astype(np.float64)
        self.weights[name] = values
        held = np.ascontiguousarray(stored(values), "<f4")
        self.tensors.append((name, list(held.shape[::-1]), F32, held.tobytes()))

    def factors(self, name, stored):
        self.add(f"{name}.weight", (STREAMS,), stored, scale=2.0)

    def sublayer(self, name, norm):
        self.factors(f"{name}_read", sigmoid)
        self.factors(f"{name}_mix", lambda x: np.diag(1 - 0.1 * sigmoid(-x)))
        self.factors(f"{name}_write", lambda x: 2 * sigmoid(x))
        self.add(f"{norm}.weight", (HIDDEN,))

    def block(self, name, kinds):
        self.sublayer(f"{name}.hc_attn", f"{name}.attn_norm")

        def add(tensor, *shape, **options):
            self.add(f"{name}.{tensor}", shape, **options)

        def by_update(width):
            """Rows [head][update][width] as [update][head][width]."""
            return lambda rows: (
                rows.reshape(HEADS, UPDATES, width, -1)
                .swapaxes(0, 1)
                .reshape(rows.shape)
            )

        if kinds[0] == "M":
            q, k, v = (HEADS * width for width in (KEY, UPDATES * KEY, UPDATES * VALUE))

            def filters(rows):
                parts = np.split(rows, [q, q + k])
                return np.concatenate(
                    [parts[0], by_update(KEY)(parts[1]), by_update(VALUE)(parts[2])]
                )

            add("attn_q.weight", q, HIDDEN)
            add("attn_k.weight", k, HIDDEN, stored=by_update(KEY))
            add("attn_v.weight", v, HIDDEN, stored=by_update(VALUE))
            add("attn_gate.weight", HEADS * VALUE, HIDDEN)
            add("ssm_beta.weight", HEADS * UPDATES, HIDDEN, stored=by_update(1))
            add("ssm_alpha.weight", HEADS, HIDDEN)
            add("ssm_conv1d.weight", q + k + v, TAPS, stored=filters)
            add("ssm_a.weight", HEADS, stored=lambda x: -np.exp(x))
            add("ssm_dt.bias", HEADS)
            add("ssm_norm.weight", HEADS * VALUE)
            add("attn_output.weight", HIDDEN, HEADS * VALUE)
        else:
            add("attn_q.weight", QUERY_HEADS * HEAD_DIM, HIDDEN)
            add("attn_k.weight", HEAD_DIM, HIDDEN)
            add("attn_v.weight", HEAD_DIM, HIDDEN)
            add("attn_output.weight", HIDDEN, QUERY_HEADS * HEAD_DIM)
            add("indexer.attn_q_b.weight", INDEX_HEADS * INDEX_DIM, HIDDEN)
            add("indexer.attn_k.weight", INDEX_DIM, HIDDEN)
            add("indexer.proj.weight", INDEX_HEADS, HIDDEN)
            for norm, width in (("q_norm", HIDDEN), ("k_norm", INDEX_DIM)):
                add(f"indexer.{norm}.weight", width)
                add(f"indexer.{norm}.bias", width)
        if kinds[1:]:
            self.sublayer(f"{name}.hc_ffn", f"{name}.ffn_norm")
        if kinds[1:] == "-":
            add("ffn_up.weight", DENSE, HIDDEN)
            add("ffn_down.weight", HIDDEN, DENSE)
        elif kinds[1:] == "E":
            self.factors(f"{name}.hc_moe_read", sigmoid)
            add("ffn_pre_exp_norm.weight", HIDDEN)
            add("ffn_gate_inp.weight", EXPERTS, HIDDEN)
            add("exp_probs_b.bias", EXPERTS)
            add("ffn_latent_down.weight", LATENT, HIDDEN)
            add("ffn_latent_up.weight", HIDDEN, LATENT)
            add("ffn_routed_norm.weight", LATENT)
            add("ffn_up_exps.weight", EXPERTS, WIDTH, LATENT)
            add("ffn_down_exps.weight", EXPERTS, LATENT, WIDTH)
            add("ffn_up_shexp.weight", WIDTH, HIDDEN)
            add("ffn_down_shexp.weight", HIDDEN, WIDTH)

    def write(self, path, **changes):
        def blocks(kind, size):
            return [size if kind in kinds else 0 for kinds in BLOCKS]

        header = {
            "block_count": len(BLOCKS),
            "embedding_length": HIDDEN,
            "feed_forward_length": blocks("-", DENSE),
            "attention.head_count": QUERY_HEADS,
            "attention.head_count_kv": blocks("*", 1),
            "attention.key_length": HEAD_DIM,
            "attention.layer_norm_rms_epsilon": NORM_EPS,
            "attention.layer_norm_epsilon": INDEX_EPS,
            "attention.indexer.head_count": INDEX_HEADS,
            "attention.indexer.key_length": INDEX_DIM,
            "attention.indexer.top_k": SELECTED,
            "expert_count": EXPERTS,
            "expert_used_count": PER_TOKEN,
            "expert_feed_forward_length": blocks("E", WIDTH),
            "expert_weights_scale": SCALE,
            "router_bias_space": "score",
            "ssm.conv_kernel": TAPS,
            "ssm.group_count": HEADS,
            "ssm.state_size": KEY,
            "ssm.inner_size": HEADS * VALUE,
            "hyper_connection.count": STREAMS,
        } | changes
        metadata = {"general.architecture": reference.ARCHITECTURE} | {
            f"{reference.ARCHITECTURE}.{key}": value for key, value in header.items()
        }
        return fixture_files.write_gguf(path, metadata, self.tensors)


class Forward64:
    """The definition, a token at a time."""

    def __init__(self, checkpoint, bias_on_logits=False, served=False):
        self.w, self.bias_on_logits = checkpoint.weights, bias_on_logits
        # An input as a matrix reads it, and a row as the cache holds it.
        self.input = (lambda x: fp8(x, 32)) if served else (lambda x: x)
        self.kept = (lambda x: fp8(x, 128)) if served else (lambda x: x)
        self.inputs = [[np.zeros(0)] * (TAPS - 1) for _ in BLOCKS]
        self.memory = [np.zeros((HEADS, VALUE, KEY)) for _ in BLOCKS]
        self.past = [[] for _ in BLOCKS]
        self.experts = {}

    def read(self, streams, name, norm):
        factors = sigmoid(self.w[f"{name}.weight"])
        return rms(
            sum(f * h for f, h in zip(factors, streams)), self.w[f"{norm}.weight"]
        )

    def write(self, streams, name, output):
        keep = 1 - 0.1 * sigmoid(-self.w[f"{name}_mix.weight"])
        gain = 2 * sigmoid(self.w[f"{name}_write.weight"])
        return [k * h + g * output for k, g, h in zip(keep, gain, streams)]

    def delta(self, index, x, w):
        raw = np.concatenate([w(f"attn_{part}.weight") @ x for part in "qkv"])
        self.inputs[index] = [
            row if len(row) else np.zeros_like(raw) for row in self.inputs[index]
        ][1 - TAPS :] + [raw]
        filters = w("ssm_conv1d.weight")
        mixed = sum(
            row * filters[:, tap] for tap, row in enumerate(self.inputs[index][-TAPS:])
        )
        mixed = mixed * sigmoid(mixed)
        z = w("attn_gate.weight") @ x
        beta = sigmoid(w("ssm_beta.weight") @ x)
        rate = np.log1p(np.exp(w("ssm_alpha.weight") @ x + w("ssm_dt.bias")))
        outputs = []
        for head in range(HEADS):

            def part(begin, width, at):
                values = mixed[begin + at * width : begin + (at + 1) * width]
                return (
                    values / math.sqrt(values @ values + 1e-6)
                    if width == KEY
                    else values
                )

            memory = math.exp(-math.exp(w("ssm_a.weight")[head]) * rate[head])
            memory = memory * self.memory[index][head]
            for update in range(UPDATES):
                at = head * UPDATES + update
                k = part(HEADS * KEY, KEY, at)
                v = part(HEADS * KEY * (1 + UPDATES), VALUE, at)
                memory = memory + beta[at] * np.outer(v - memory @ k, k)
            self.memory[index][head] = memory
            rows = slice(head * VALUE, (head + 1) * VALUE)
            read = memory @ part(0, KEY, head) / math.sqrt(KEY)
            gated = read * z[rows] * sigmoid(z[rows])
            outputs.append(rms(gated, w("ssm_norm.weight")[rows]))
        return w("attn_output.weight") @ np.concatenate(outputs)

    def attention(self, index, x, w):
        def layer_norm(x, name):
            x = (x - x.mean()) / math.sqrt(x.var() + INDEX_EPS)
            return x * w(f"indexer.{name}.weight") + w(f"indexer.{name}.bias")

        told = self.input(x)
        key = self.kept(layer_norm(w("indexer.attn_k.weight") @ x, "k_norm"))
        held = [self.kept(w(f"attn_{part}.weight") @ told) for part in "kv"]
        self.past[index].append((key, *held))
        past = self.past[index]
        q = w("indexer.attn_q_b.weight") @ self.input(layer_norm(x, "q_norm"))
        q = self.kept(q)
        g = w("indexer.proj.weight") @ x / math.sqrt(INDEX_HEADS * INDEX_DIM)
        scores = [
            sum(
                g[h] * max(part @ key, 0)
                for h, part in enumerate(np.split(q, INDEX_HEADS))
            )
            for key, _, _ in past
        ]
        ranked = sorted(range(len(past)), key=lambda token: (-scores[token], token))
        chosen = [past[token] for token in ranked[:SELECTED]]
        context = []
        for head in np.split(w("attn_q.weight") @ told, QUERY_HEADS):
            weights = np.exp([head @ k / math.sqrt(HEAD_DIM) for _, k, _ in chosen])
            context.append(
                sum(p * v for p, (_, _, v) in zip(weights / weights.sum(), chosen))
            )
        return w("attn_output.weight") @ self.input(np.concatenate(context))

    def mixture(self, index, x, w):
        logits, bias = w("ffn_gate_inp.weight") @ x, w("exp_probs_b.bias")
        ranks = logits + bias if self.bias_on_logits else sigmoid(logits) + bias
        experts = sorted(range(EXPERTS), key=lambda e: -ranks[e])[:PER_TOKEN]
        self.experts.setdefault(index, []).append(experts)
        total = sum(sigmoid(logits[e]) for e in experts)
        latent = self.input(w("ffn_latent_down.weight") @ x)
        routed = sum(
            sigmoid(logits[e])
            / total
            * SCALE
            * (
                w("ffn_down_exps.weight")[e]
                @ self.input(activation(w("ffn_up_exps.weight")[e] @ latent))
            )
            for e in experts
        )
        routed = rms(routed, w("ffn_routed_norm.weight"))
        return w("ffn_latent_up.weight") @ routed

    def token(self, token):
        """What each block's mixer and the head read of the next token, and its logits."""
        streams = [self.w["token_embd.weight"][token]] * STREAMS
        read = []
        for index, kinds in enumerate(BLOCKS):
            name = f"blk.{index}"

            def w(tensor, name=name):
                return self.w[f"{name}.{tensor}"]

            x = self.read(streams, f"{name}.hc_attn_read", f"{name}.attn_norm")
            read.append(x)
            if kinds[1:] == "E":
                routed = self.read(
                    streams, f"{name}.hc_moe_read", f"{name}.ffn_pre_exp_norm"
                )
            mixer = self.delta if kinds[0] == "M" else self.attention
            streams = self.write(streams, f"{name}.hc_attn", mixer(index, x, w))
            if not kinds[1:]:
                continue
            x = self.read(streams, f"{name}.hc_ffn_read", f"{name}.ffn_norm")
            suffix = "_shexp" if kinds[1:] == "E" else ""
            out = activation(w(f"ffn_up{suffix}.weight") @ self.input(x))
            out = w(f"ffn_down{suffix}.weight") @ self.input(out)
            if kinds[1:] == "E":
                out = out + self.mixture(index, routed, w)
            streams = self.write(streams, f"{name}.hc_ffn", out)
        read.append(self.read(streams, "hc_head_read", "output_norm"))
        return read, self.w["output.weight"] @ read[-1]


class ForwardTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.path = self.directory / "model.gguf"
        self.checkpoint = Checkpoint()

    def close(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=2e-5 * np.abs(expected).max())

    def test_the_forward_is_the_definition_s_past_the_selected_tokens(self):
        for space, served in (("score", False), ("logit", False), ("score", True)):
            with self.subTest(space=space, served=served):
                self.checkpoint.write(self.path, router_bias_space=space)
                model = reference.NemoChonkModel(self.path, served)
                captures = range(len(BLOCKS) + 1)
                result = reference.forward(model, TOKENS, captures)
                exact = Forward64(self.checkpoint, space == "logit", served)
                read, logits = zip(*map(exact.token, TOKENS))
                self.close(result.logits, np.array(logits))
                for block in captures:
                    self.close(
                        result.captures[block], np.array([r[block] for r in read])
                    )
                for block, (experts, _) in result.routes.items():
                    self.assertEqual(experts.tolist(), exact.experts[block])
                for block, (carry, memory) in result.states.items():
                    self.close(carry, np.array(exact.inputs[block][1 - TAPS :]))
                    self.close(memory, exact.memory[block])

    def test_a_scale_is_the_least_that_holds_its_values(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal((8, 256)) * 2.0 ** rng.integers(-18, 4, (8, 256))
        x[0] = 0
        # A largest value that its scale holds exactly, beside ones near its least.
        x[1] *= 2.0**-14
        x[1, ::32] = 448 * 2.0**-9
        x = x.astype(np.float32)
        for block in (32, 128):
            expected = fp8(x.astype(np.float64), block).reshape(x.shape)
            np.testing.assert_array_equal(reference.fp8(x, block), expected)

    def test_blocks_go_on_from_the_streams_of_those_before(self):
        self.checkpoint.write(self.path)
        tokens = self.directory / "tokens.txt"
        tokens.write_text(" ".join(map(str, TOKENS)))
        whole = reference.forward(reference.NemoChonkModel(self.path), TOKENS).logits
        for blocks in ("0-1", "2", "3-4"):
            command = ["reference", str(self.path), str(tokens), str(self.directory)]
            with (
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch("sys.argv", [*command, "--blocks", blocks]),
            ):
                reference.main()
        np.testing.assert_array_equal(np.load(self.directory / "logits.npy"), whole)
        self.assertIn("experts", np.load(self.directory / "block02.npz"))


if __name__ == "__main__":
    unittest.main()
