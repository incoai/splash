"""Hy4-flash (GGUF architecture hy_v4_flash) CPU reference forward pass.

An fp32 numpy forward of Tencent's Hy4-flash, read from the split GGUF with
gguf-py, which dequantizes each tensor as it is read (IQ2_XXS, Q4_K, Q8_0,
BF16; the F8_E4M3 Engram table is decoded here). It streams one layer at a
time and one routed expert at a time, so its memory is one layer's
non-expert weights in fp32 plus a few experts (a few GB; the LM head, 1.5 GB
in fp32, at the end).

The formulas, as this file computes them:

- token_embd -> 4 identical hyper-connection streams.
- Each trunk layer 0..41: Engram on the streams (layers 1, 11, 21, 31), then
  attention and FFN halves, each HC_pre (8 sigmoid mixes, no comb) ->
  RMSNorm -> branch -> sandwich RMSNorm -> HC_post (stream += post * y).
- Attention: absorbed MLA (q_a/q_b, kv_a 512 latent + 64 RoPE key, per-head
  k_b/v_b; RoPE rotates adjacent pairs 2i, 2i + 1), learnable sinks, elementwise sigmoid gate, scale 1/16. Window
  512 on the 30 SWA layers (RoPE base 1e4); the 12 sparse layers (base 1e7)
  attend the top 511 completed groups and the current group's causal tail.
  At up to 2048 tokens this is identical to dense causal attention.
- FFN: layer 0 dense SwiGLU; MoE layers: sigmoid router with selection bias,
  top 16 of 512, normalised and scaled by 3.998, experts in a 1536 latent
  (ffn_routed_down / ffn_routed_up) with SwiGLU clamped at 10, plus an
  unclamped shared expert at 3072.
- HC head mix -> output_norm -> BF16 LM head.
- Optional: the MTP block (blk.42) over the prompt, fed h after or before
  output_norm, and the compressed indexer's per-group scores.

Usage (gguf-py from LLAMA_CPP, a llama.cpp checkout, when gguf is not installed):

    python -I dev/tools/hy4_reference.py MODEL-00001-of-00002.gguf \\
        OUT_DIR --tokens 120000,3,4 --gguf-py LLAMA_CPP/gguf-py \\
        --ggml-lib LLAMA_CPP/build/bin/libggml-base.dylib [--mtp] [--indexer]

--ggml-lib dequantizes with ggml's C rows (bit-identical to gguf-py, ~50x
faster on a warm machine: a 117-token forward takes ~16 s instead of ~10 min).

Outputs in OUT_DIR: tokens.npy, logits.npy [T, vocab], hidden.npy (after
output_norm), streams_<il>.npy (the 4 streams after layer il, [T, 4, 3072],
with --dump-streams; also attn_in/attn_out and two KV samples), experts.npy / expert_weights.npy [layer, T, 16]
(layer 1..41), engram_ids.npy [4, T, 16], engram_rows.npy [4, T, 16, 96],
indexer_selected_<il>.npy (sorted group IDs with -1 padding) and
indexer_scores_<il>.npy (sampled positions in indexer_score_positions.npy)
with --dump-streams or --indexer, mtp_logits_post.npy /
mtp_logits_pre.npy and mtp_logits_chain.npy (--mtp), reference.json (settings, top-5 per position,
layer norms, timings).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np

gguf = None  # imported in main(), after --gguf-py

ARCH = "hy_v4_flash"
ENGRAM_TABLE = "per_layer_token_embd.weight"
ENGRAM_EPS = np.float32(1.1920929e-7)  # FLT_EPSILON, every Engram norm
HC = 4
ATTENTION_TILE = 128


# ---------------------------------------------------------------- GGUF access


def field_value(field):
    try:
        value = field.contents()
    except Exception:  # noqa: BLE001 - old gguf-py
        value = [field.parts[i].tolist() for i in field.data]
        value = value[0] if len(value) == 1 else value
    return value


def e4m3_table() -> np.ndarray:
    """OCP e4m3fn: bias 7, subnormal M*2^-9, 0x7f/0xff NaN, no scale."""
    out = np.empty(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m * 2.0**-9 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        if e == 15 and m == 7:
            v = float("nan")
        out[b] = -v if b & 0x80 else v
    return out


class Model:
    """A hy_v4_flash split GGUF's tensors, each dequantized to fp32 on read."""

    def __init__(self, first: Path):
        first = first.absolute()
        reader = gguf.GGUFReader(first)
        self.meta = {
            k: field_value(f)
            for k, f in reader.fields.items()
            if not k.startswith("tokenizer.ggml.") or k.endswith("_id")
        }
        if self.meta.get("general.architecture") != ARCH:
            raise SystemExit(f"{first.name} is not a {ARCH} GGUF")
        count = int(self.meta.get("split.count", 1))
        paths = [first]
        if count > 1:
            suffix = f"-00001-of-{count:05d}.gguf"
            if not first.name.endswith(suffix):
                raise SystemExit(f"{first.name} is not the first part (…{suffix})")
            stem = first.name[: -len(suffix)]
            paths = [
                first.with_name(f"{stem}-{k:05d}-of-{count:05d}.gguf")
                for k in range(1, count + 1)
            ]
        self.tensors = {}
        for path in paths:
            part = reader if path == first else gguf.GGUFReader(path)
            for t in part.tensors:
                self.tensors[t.name] = t
        self.e4m3 = e4m3_table()

    def m(self, key: str, default=None):
        name = f"{ARCH}.{key}"
        return self.meta[name] if default is None else self.meta.get(name, default)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def use_ggml(self, lib: Path):
        """Dequantize with ggml's C rows (libggml-base) instead of gguf-py's
        numpy, whose large temporaries make it slow once the page cache is
        full. Same block formats; ctypes releases the GIL."""
        import ctypes  # noqa: PLC0415

        so = ctypes.CDLL(str(lib.expanduser()))
        Q = gguf.GGMLQuantizationType
        names = {
            Q.IQ2_XXS: "dequantize_row_iq2_xxs",
            Q.IQ2_S: "dequantize_row_iq2_s",
            Q.Q4_K: "dequantize_row_q4_K",
            Q.Q8_0: "dequantize_row_q8_0",
            Q.BF16: "ggml_bf16_to_fp32_row",
        }
        self.ggml = {}
        for qtype, sym in names.items():
            fn = getattr(so, sym)
            fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
            fn.restype = None
            self.ggml[qtype] = fn

    def dequant(self, data, qtype) -> np.ndarray:
        fn = getattr(self, "ggml", {}).get(qtype)
        if fn is None:
            return np.asarray(gguf.dequantize(data, qtype), dtype=np.float32)
        raw = np.ascontiguousarray(data).view(np.uint8)
        elems, nbytes = gguf.GGML_QUANT_SIZES[qtype]
        out = np.empty(raw.shape[:-1] + (raw.shape[-1] // nbytes * elems,), np.float32)
        fn(raw.ctypes.data, out.ctypes.data, out.size)
        return out

    def tensor(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return self.dequant(t.data, t.tensor_type)

    def rows(self, name: str, rows) -> np.ndarray:
        t = self.tensors[name]
        return self.dequant(t.data[rows], t.tensor_type)

    def expert(self, name: str, e: int) -> np.ndarray:
        t = self.tensors[name]
        return self.dequant(t.data[e], t.tensor_type)

    def engram_rows(self, ids: np.ndarray) -> np.ndarray:
        t = self.tensors[ENGRAM_TABLE]
        rows = np.asarray(t.data[ids.ravel()])
        values = (
            self.e4m3[rows.view(np.uint8)]
            if int(t.tensor_type) == 43
            else self.dequant(rows, t.tensor_type)
        )
        return values.reshape(*ids.shape, -1)


# ---------------------------------------------------------------- numerics


def rms(x: np.ndarray, eps) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def silu(x):
    return x * sigmoid(x)


def rope(x: np.ndarray, pos: np.ndarray, base: float) -> np.ndarray:
    """Rotate the last 64 dims of x [T, ..., 64] at positions pos [T], in
    adjacent pairs (2i, 2i + 1), as ggml's NORM RoPE pairs them."""
    n = x.shape[-1]
    inv = base ** (-np.arange(0, n, 2, dtype=np.float64) / n)
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    shape = (len(pos),) + (1,) * (x.ndim - 2) + (n // 2,)
    cos = np.cos(ang).astype(np.float32).reshape(shape)
    sin = np.sin(ang).astype(np.float32).reshape(shape)
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


# ---------------------------------------------------------------- forward


class Forward:
    def __init__(self, model: Model, args):
        self.model, self.args = model, args
        self.eps = float(model.m("attention.layer_norm_rms_epsilon"))
        self.hc_eps = float(model.m("hyper_connection.epsilon"))
        self.hc_mag = float(model.m("hyper_connection.magnitude"))
        self.heads = list(model.m("attention.head_count"))
        self.swa = [bool(v) for v in model.m("attention.sliding_window_pattern")]
        self.window = int(model.m("attention.sliding_window"))
        self.base = float(model.m("rope.freq_base"))
        self.base_swa = float(model.m("rope.freq_base_swa"))
        self.n_layer = int(model.m("block_count")) - int(
            model.m("nextn_predict_layers", 0)
        )
        self.dense = int(model.m("leading_dense_block_count"))
        self.top_k = int(model.m("expert_used_count"))
        self.route_scale = np.float32(model.m("expert_weights_scale"))
        self.clamp = list(model.m("swiglu_clamp_exp"))
        self.ple_layers = [int(v) for v in model.m("ple.layers")]
        self.ngram = int(model.m("ple.ngram_size"))
        self.ple_heads = int(model.m("ple.heads_per_ngram"))
        self.idx_types = [bool(v) for v in model.m("attention.indexer.types")]
        self.idx_heads = int(model.m("attention.indexer.head_count"))
        self.idx_dim = int(model.m("attention.indexer.key_length"))
        self.kpool = int(model.m("attention.indexer.kpool"))
        self.idx_top = int(model.m("attention.indexer.top_k"))
        self.experts, self.expert_weights, self.route_scores = [], [], []
        self.engram_ids, self.engram_rows_out = [], []
        self.norms = []
        self.pool = concurrent.futures.ThreadPoolExecutor(args.threads)

    def w(self, il: int, name: str) -> np.ndarray:
        return self.model.tensor(f"blk.{il}.{name}.weight")

    def norm(self, x, il, name):
        return rms(x, self.eps) * self.w(il, name)

    # -- hyper-connections
    def hc_pre(self, X, il, half):
        fn, scale, base = (
            self.w(il, f"hc_{half}_{k}") for k in ("fn", "scale", "base")
        )
        mix = (
            rms(X.reshape(X.shape[0], -1), self.eps) @ fn.T
        )  # stream-major s*3072 + d; [T, 8]
        pre = sigmoid(mix[:, :HC] * scale[0] + base[:HC]) + np.float32(self.hc_eps)
        post = self.hc_mag * sigmoid(mix[:, HC:] * scale[1] + base[HC:]) + np.float32(
            self.hc_eps
        )
        u = np.einsum("ts,tsd->td", pre, X)
        return u.astype(np.float32), post.astype(np.float32)

    def hc_post(self, X, y, post):
        return X + post[:, :, None] * y[:, None, :]

    def hc_head(self, X):
        fn = self.model.tensor("output_hc_fn.weight")
        scale = self.model.tensor("output_hc_scale.weight")
        base = self.model.tensor("output_hc_base.weight")
        mix = rms(X.reshape(X.shape[0], -1), self.eps) @ fn.T
        pre = sigmoid(mix * scale[0] + base) + np.float32(self.hc_eps)
        return np.einsum("ts,tsd->td", pre, X).astype(np.float32)

    # -- Engram
    def engram_hash(self, tokens, e):
        m = self.model
        tmap = np.asarray(m.m("engram.token_map"), np.int64)
        pad = int(tmap[int(m.m("engram.pad_token_id"))])
        mult = [int(v) for v in m.m("ple.layer_multipliers")][
            e * self.ngram : (e + 1) * self.ngram
        ]
        cols = (self.ngram - 1) * self.ple_heads
        primes = [int(v) for v in m.m("ple.head_vocab_sizes")][
            e * cols : (e + 1) * cols
        ]
        offs = [int(v) for v in m.m("ple.head_offsets")][e * cols : (e + 1) * cols]
        mask = (1 << 64) - 1
        cid = lambda t: int(tmap[t]) if 0 <= t < len(tmap) else None  # noqa: E731
        ids = np.zeros((len(tokens), cols), np.int64)
        for i, tok in enumerate(tokens):
            toks = [cid(int(tok)) if cid(int(tok)) is not None else pad]
            for s in range(1, self.ngram):
                c = cid(int(tokens[i - s])) if i - s >= 0 else None
                toks.append(pad if c is None else c)
            rolling = (toks[0] * mult[0]) & mask
            for o in range(1, self.ngram):
                rolling ^= (toks[o] * mult[o]) & mask
                for h in range(self.ple_heads):
                    col = (o - 1) * self.ple_heads + h
                    ids[i, col] = rolling % primes[col] + offs[col]
        return ids

    def engram(self, X, il, e, tokens):
        ids = self.engram_hash(tokens, e)
        rows = self.model.engram_rows(ids)  # [T, 16, 96]
        self.engram_ids.append(ids)
        self.engram_rows_out.append(rows)
        T, cols, dim = rows.shape
        r = rms(rows, ENGRAM_EPS) * self.w(
            il, "engram_lookup_norm"
        )  # [16, 96]; valid = 1 for text
        kv = r.reshape(T, cols * dim) @ self.w(il, "engram_kv").T  # [T, 15360]
        kv = kv.reshape(T, HC + 1, -1) + self.w(il, "engram_kv_b")  # [5, 3072]
        key, value = kv[:, :HC], kv[:, HC]
        d = X.shape[-1]
        dot = np.sum(
            rms(X, ENGRAM_EPS) * rms(key, ENGRAM_EPS) * self.w(il, "engram_gate"), -1
        ) / np.sqrt(np.float32(d))
        sign = np.where(dot < 0, -1.0, 1.0).astype(np.float32)
        gate = sigmoid(sign * np.sqrt(np.maximum(np.abs(dot), 1e-6)))  # [T, 4]
        signal = rms(value, ENGRAM_EPS) * self.w(il, "engram_pre_gamma")  # [T, 3072]
        scale = gate[:, :, None] + self.w(il, "engram_hc_scale")  # [T, 4, 3072]
        return X + signal[:, None, :] * scale

    # -- attention
    def attention_latents(self, il, c, pos, base):
        T, H = len(c), self.heads[il]
        qr = self.norm(c @ self.w(il, "attn_q_a").T, il, "attn_q_a_norm")  # [T, 1024]
        q = (qr @ self.w(il, "attn_q_b").T).reshape(T, H, 256)
        q_nope, q_pe = q[..., :192], rope(q[..., 192:], pos, base)
        kvp = c @ self.w(il, "attn_kv_a_mqa").T  # [T, 576]
        ckv = self.norm(kvp[:, :512], il, "attn_kv_a_norm")
        k_pe = rope(kvp[:, 512:], pos, base)
        kb = self.w(il, "attn_k_b")  # [H, 512, 192]
        q_abs = np.einsum("thd,hcd->thc", q_nope, kb)
        Q = np.concatenate([q_abs, q_pe], -1)  # [T, H, 576]
        K = np.concatenate([ckv, k_pe], -1)  # [T, 576]
        return qr, Q, K, ckv

    def attention(
        self, il, c, pos, kv_dump: Path | None = None, index_dump: Path | None = None
    ):
        H = self.heads[il]
        swa = self.swa[il]
        base = self.base_swa if swa else self.base
        T = c.shape[0]
        qr, Q, K, ckv = self.attention_latents(il, c, pos, base)
        if kv_dump is not None:
            np.save(kv_dump, K)
        has_indexer = il < self.n_layer and self.idx_types[il]
        selection = None
        if has_indexer and not self.args.dense_attention:
            selection, score_positions, scores = self.indexer_selection(
                il, c, qr, pos, base, index_dump is not None
            )
            if index_dump is not None:
                np.save(index_dump / f"indexer_selected_{il}.npy", selection)
                np.save(index_dump / f"indexer_scores_{il}.npy", scores)
                np.save(index_dump / "indexer_score_positions.npy", score_positions)

        sink = self.w(il, "attn_sinks")[:, None, None]  # [H, 1, 1]
        if T <= self.idx_top:
            # Use the original BLAS shapes for the dense-vs-sparse self-check.
            allowed = pos[None, :] <= pos[:, None]
            if swa:
                allowed &= (pos[:, None] - pos[None, :]) < self.window
            if selection is not None:
                allowed &= self.selection_mask(selection, 0, T, T)
            o_lat = self.attend(Q, K, ckv, allowed, sink)
        else:
            # Bound the score tensor independently of the prompt length.
            o_lat = np.empty((T, H, ckv.shape[-1]), dtype=np.float32)
            for first in range(0, T, ATTENTION_TILE):
                end = min(first + ATTENTION_TILE, T)
                start = max(0, first - self.window + 1) if swa else 0
                query, keys = pos[first:end, None], pos[None, start:end]
                allowed = keys <= query
                if swa:
                    allowed &= (query - keys) < self.window
                if selection is not None:
                    allowed &= self.selection_mask(selection, first, end, end)
                o_lat[first:end] = self.attend(
                    Q[first:end], K[start:end], ckv[start:end], allowed, sink
                )
        return self.attention_output(il, c, o_lat)

    def attention_output(self, il, c, o_lat):
        o = np.einsum("thc,hvc->thv", o_lat, self.w(il, "attn_v_b")).reshape(
            len(c), self.heads[il] * 256
        )
        g = sigmoid(c @ self.w(il, "attn_gate").T)
        out = (o * g) @ self.w(il, "attn_output").T
        return self.norm(out, il, "post_attention_norm")

    @staticmethod
    def attend(q, k, v, allowed, sink):
        scores = q.transpose(1, 0, 2) @ k.T
        scores *= np.float32(1 / 16)
        np.copyto(scores, -np.inf, where=~allowed[None])
        mx = np.maximum(scores.max(-1, keepdims=True), sink)
        scores -= mx
        p = np.exp(scores, out=scores)
        p /= p.sum(-1, keepdims=True) + np.exp(sink - mx)
        return (p @ v).transpose(1, 0, 2)

    def selection_mask(self, selected, first, end, keys):
        groups = self.kpool
        keep = np.zeros((end - first, (keys + groups - 1) // groups), dtype=bool)
        rows, columns = np.nonzero(selected[first:end] >= 0)
        keep[rows, selected[first + rows, columns]] = True
        keep[np.arange(end - first), np.arange(first, end) // groups] = True
        # The caller's causal mask truncates the current group at its query.
        return np.repeat(keep, groups, axis=1)[:, :keys]

    def indexer_selection(self, il, c, qr, pos, base, dump_scores):
        T, nh, dim, G = c.shape[0], self.idx_heads, self.idx_dim, self.kpool
        top = self.idx_top // G - 1
        count = T // G
        positions = np.arange(T, dtype=np.int32)
        visible = positions // G
        selected = np.full((T, top), -1, dtype=np.int32)
        # All earlier groups survive for these rows. Later rows require scores.
        dense_rows = min(T, (top + 1) * G)
        earlier = np.arange(top, dtype=np.int32)
        selected[:dense_rows] = np.where(
            earlier < visible[:dense_rows, None], earlier, -1
        )
        sample = (
            np.unique(np.linspace(0, T - 1, min(24, T), dtype=np.int32))
            if dump_scores
            else positions[:0]
        )
        scores = np.full((len(sample), count), -np.inf, dtype=np.float32)
        if not count or (dense_rows == T and not len(sample)):
            return selected, sample, scores

        iq = (qr @ self.w(il, "indexer.attn_q_b").T).reshape(T, nh, dim)
        iq[..., -64:] = rope(iq[..., -64:], pos, base)
        ik = self.norm(c @ self.w(il, "indexer.attn_k").T, il, "indexer.k_norm")
        pooled = self.indexer_pool(il, ik, pos, base)
        weights = (c @ self.w(il, "indexer.proj").T) / np.sqrt(np.float32(nh * dim))
        if len(sample):
            scores[:] = self.indexer_scores(
                iq[sample], pooled, weights[sample], visible[sample]
            )
        for first in range(dense_rows, T, ATTENTION_TILE):
            end = min(first + ATTENTION_TILE, T)
            keys = pooled[: visible[end - 1]]
            score = self.indexer_scores(
                iq[first:end], keys, weights[first:end], visible[first:end]
            )
            # Stable ranking breaks equal scores by their lower group ID.
            live = np.argsort(-score, axis=1, kind="stable")[:, :top]
            selected[first:end] = np.sort(live, axis=1)
        return selected, sample, scores

    @staticmethod
    def indexer_scores(iq, keys, weights, visible):
        scores = np.zeros((len(iq), len(keys)), dtype=np.float32)
        for head in range(iq.shape[1]):
            dot = iq[:, head] @ keys.T
            scores += weights[:, head, None] * np.maximum(dot, 0, out=dot)
        scores[np.arange(len(keys))[None, :] >= visible[:, None]] = -np.inf
        return scores

    def indexer_pool(self, il, ik, pos, base):
        groups, dim = len(ik) // self.kpool, self.idx_dim
        shape = (groups, self.kpool, dim)
        ik = ik[: groups * self.kpool]

        # llama.cpp's default index-cache format rounds iv/ig and the pooled key.
        def cache(x):
            return x.astype(np.float16).astype(np.float32)

        iv = cache(ik @ self.w(il, "indexer_compressor_value").T).reshape(shape)
        ig = cache(ik @ self.w(il, "indexer_compressor_gate").T).reshape(shape)
        lg = ig + self.w(il, "indexer_compressor_ape")
        pr = np.exp(lg - lg.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        pooled = self.norm((pr * iv).sum(1), il, "indexer_compressor_norm")
        pooled[:, -64:] = rope(pooled[:, -64:], pos[: len(ik) : self.kpool], base)
        return cache(pooled)

    # -- FFN
    def dense_ffn(self, il, x):
        g, u = x @ self.w(il, "ffn_gate").T, x @ self.w(il, "ffn_up").T
        return (silu(g) * u) @ self.w(il, "ffn_down").T

    def moe(self, il, x, record=True):
        logits = x @ self.w(il, "ffn_gate_inp").T  # F32 weights
        p = sigmoid(logits)
        bias = self.model.tensor(f"blk.{il}.exp_probs_b.bias")
        scores = p + bias
        sel = np.argsort(-scores, axis=1, kind="stable")[:, : self.top_k]
        wk = np.take_along_axis(p, sel, 1)
        wk = (
            wk
            / np.maximum(wk.sum(1, keepdims=True), np.float32(6.103515625e-5))
            * self.route_scale
        )
        if record:
            self.experts.append(sel.astype(np.int32))
            self.expert_weights.append(wk.astype(np.float32))
            if self.args.dump_streams:
                self.route_scores.append(scores.astype(np.float32))
        z = x @ self.w(il, "ffn_routed_down").T  # [T, 1536]
        limit = np.float32(self.clamp[il])
        acc = np.zeros_like(z)

        def run(e):
            rows, slot = np.nonzero(sel == e)
            gate = self.model.expert(f"blk.{il}.ffn_gate_exps.weight", e)
            up = self.model.expert(f"blk.{il}.ffn_up_exps.weight", e)
            down = self.model.expert(f"blk.{il}.ffn_down_exps.weight", e)
            zr = z[rows]
            h = silu(np.minimum(zr @ gate.T, limit)) * np.clip(zr @ up.T, -limit, limit)
            return rows, wk[rows, slot][:, None] * (h @ down.T)

        for rows, y in self.pool.map(run, np.unique(sel).tolist()):
            np.add.at(acc, rows, y)
        m = acc @ self.w(il, "ffn_routed_up").T
        sh = (
            silu(x @ self.w(il, "ffn_gate_shexp").T)
            * (x @ self.w(il, "ffn_up_shexp").T)
        ) @ self.w(il, "ffn_down_shexp").T
        return m + sh

    # -- the trunk
    def run(self, tokens: np.ndarray, out: Path | None):
        T = len(tokens)
        if self.args.dense_attention and T > self.idx_top:
            raise SystemExit(
                f"--dense-attention requires no more than {self.idx_top} tokens"
            )
        if self.args.mtp and T > self.idx_top:
            raise SystemExit(f"--mtp reference is limited to {self.idx_top} tokens")
        pos = np.arange(T)
        x0 = self.model.rows("token_embd.weight", tokens)
        X = np.repeat(x0[:, None, :], HC, axis=1).astype(np.float32)
        engram_at = {il: e for e, il in enumerate(self.ple_layers)}
        layers = min(self.args.layers or self.n_layer, self.n_layer)
        timings = []
        dump = out if self.args.dump_streams else None
        sliding_sample = next((il for il in range(layers) if self.swa[il]), None)
        for il in range(layers):
            t0 = time.time()
            if il in engram_at:
                X = self.engram(
                    X, self.ple_layers[engram_at[il]], engram_at[il], tokens
                )
            if dump is not None:
                np.save(dump / f"attn_in_{il}.npy", X)
            kv_dump = (
                dump / f"kv_{il}.npy"
                if dump is not None and il in (0, sliding_sample)
                else None
            )
            u, post = self.hc_pre(X, il, "attn")
            index_dump = out if self.args.indexer or self.args.dump_streams else None
            a = self.attention(
                il, self.norm(u, il, "attn_norm"), pos, kv_dump, index_dump
            )
            X = self.hc_post(X, a, post)
            if dump is not None:
                np.save(dump / f"attn_out_{il}.npy", X)
            u, post = self.hc_pre(X, il, "ffn")
            f = self.norm(u, il, "ffn_norm")
            f = self.dense_ffn(il, f) if il < self.dense else self.moe(il, f)
            X = self.hc_post(X, self.norm(f, il, "post_ffw_norm"), post)
            self.norms.append(float(np.sqrt(np.mean(X[-1] ** 2))))
            if dump is not None:
                np.save(dump / f"streams_{il}.npy", X)
            timings.append(time.time() - t0)
            print(
                f"layer {il:2d} {timings[-1]:6.1f}s  last-token rms {self.norms[-1]:.4f}",
                file=sys.stderr,
                flush=True,
            )
        h_pre = self.hc_head(X)
        h = rms(h_pre, self.eps) * self.model.tensor("output_norm.weight")
        return X, h, h_pre, timings

    def head(self, h):
        W = self.model.tensor("output.weight")  # [vocab, 3072]
        return (h @ W.T).astype(np.float32)

    # -- MTP (blk.42): pair (h_p, token p+1) at position p+1
    def mtp_input(self, tokens, hidden):
        il = self.n_layer
        embedding = self.model.rows("token_embd.weight", tokens)
        concat = np.concatenate(
            [
                self.norm(embedding, il, "nextn.enorm"),
                self.norm(hidden, il, "nextn.hnorm"),
            ],
            -1,
        )
        return concat @ self.w(il, "nextn.eh_proj").T

    def mtp_finish(self, z, attention):
        il = self.n_layer
        z = z + attention
        z = z + self.norm(
            self.moe(il, self.norm(z, il, "ffn_norm"), record=False),
            il,
            "post_ffw_norm",
        )
        return self.norm(z, il, "nextn.shared_head_norm")

    def mtp(self, tokens, h, chain=False):
        il = self.n_layer
        if len(tokens) < 2:
            return None, None
        if len(tokens) > self.idx_top:
            raise SystemExit(f"--mtp reference is limited to {self.idx_top} tokens")
        pos = np.arange(1, len(tokens))
        z = self.mtp_input(tokens[1:], h[:-1])
        norm = self.norm(z, il, "attn_norm")
        _, q, key, value = self.attention_latents(il, norm, pos, self.base)
        sink = self.w(il, "attn_sinks")[:, None, None]
        causal = pos[None, :] <= pos[:, None]
        latents = self.attend(q, key, value, causal, sink)
        hidden = self.mtp_finish(z, self.attention_output(il, norm, latents))
        logits = self.head(hidden)
        if not chain:
            return logits, None

        # A second prediction branches independently from each teacher-forced
        # prefix. Each branch adds one new key and sees only its own new key.
        draft = logits.argmax(-1)
        z2 = self.mtp_input(draft, hidden)
        norm2 = self.norm(z2, il, "attn_norm")
        _, q2, key2, value2 = self.attention_latents(il, norm2, pos + 1, self.base)
        history = q2.transpose(1, 0, 2) @ key.T
        history *= np.float32(1 / 16)
        np.copyto(history, -np.inf, where=~causal[None])
        own = np.einsum("thd,td->ht", q2, key2)[..., None] * np.float32(1 / 16)
        mx = np.maximum(np.maximum(history.max(-1, keepdims=True), own), sink)
        history -= mx
        weights = np.exp(history, out=history)
        self_weight = np.exp(own - mx)
        den = weights.sum(-1, keepdims=True) + self_weight + np.exp(sink - mx)
        latents2 = (weights @ value + self_weight * value2[None]) / den
        hidden2 = self.mtp_finish(
            z2, self.attention_output(il, norm2, latents2.transpose(1, 0, 2))
        )
        return logits, self.head(hidden2)


def parse_tokens(text: str) -> np.ndarray:
    if not any(ch in text for ch in ", ") and Path(text).exists():
        text = Path(text).read_text()
    text = text.replace("[", " ").replace("]", " ")
    return np.array([int(v) for v in text.replace(",", " ").split()], np.int64)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf", type=Path, help="the GGUF's first part")
    ap.add_argument("out", type=Path, help="output directory")
    ap.add_argument(
        "--tokens",
        required=True,
        help="token ids, comma/space separated, or a file of them",
    )
    ap.add_argument(
        "--gguf-py",
        type=Path,
        help="a gguf-py directory (llama.cpp/gguf-py) when gguf is not installed",
    )
    ap.add_argument(
        "--layers",
        type=int,
        default=0,
        help="run only the first N layers (debug; logits then meaningless)",
    )
    ap.add_argument("--dump-streams", action="store_true")
    ap.add_argument(
        "--indexer",
        action="store_true",
        help="dump the selected groups and sampled indexer scores",
    )
    ap.add_argument(
        "--dense-attention",
        action="store_true",
        help="use dense attention for the short-context self-check",
    )
    ap.add_argument(
        "--mtp",
        action="store_true",
        help="run blk.42 and a second chained draft from each position",
    )
    ap.add_argument(
        "--from-trunk",
        type=Path,
        help="reuse token, hidden and logit dumps from a matching trunk run with --mtp",
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--ggml-lib",
        type=Path,
        help="libggml-base of a llama.cpp build: dequantize with ggml's C rows (much faster)",
    )
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, str(args.gguf_py.expanduser()))
    global gguf
    import gguf as _gguf  # noqa: PLC0415

    gguf = _gguf
    args.out.mkdir(parents=True, exist_ok=True)
    tokens = parse_tokens(args.tokens)
    t0 = time.time()
    model = Model(args.gguf)
    if args.ggml_lib:
        model.use_ggml(args.ggml_lib)
    fwd = Forward(model, args)
    if args.from_trunk:
        if not args.mtp or not np.array_equal(
            tokens, np.load(args.from_trunk / "tokens.npy")
        ):
            ap.error("--from-trunk requires --mtp and matching token IDs")
        h, h_pre, logits = (
            np.load(args.from_trunk / f"{tag}.npy", mmap_mode="r")
            for tag in ("hidden", "hidden_pre_norm", "logits")
        )
        timings = []
    else:
        _, h, h_pre, timings = fwd.run(tokens, args.out)
        logits = fwd.head(h)
    np.save(args.out / "tokens.npy", tokens.astype(np.int32))
    np.save(args.out / "logits.npy", logits)
    np.save(args.out / "hidden.npy", h)
    np.save(args.out / "hidden_pre_norm.npy", h_pre)
    if fwd.experts:
        np.save(args.out / "experts.npy", np.stack(fwd.experts))
        np.save(args.out / "expert_weights.npy", np.stack(fwd.expert_weights))
    if fwd.route_scores:
        np.save(args.out / "route_scores.npy", np.stack(fwd.route_scores))
    if fwd.engram_ids:
        np.save(args.out / "engram_ids.npy", np.stack(fwd.engram_ids).astype(np.int32))
        np.save(args.out / "engram_rows.npy", np.stack(fwd.engram_rows_out))
    report = {
        "settings": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "tokens": tokens.tolist(),
        "top5": [np.argsort(-row)[:5].tolist() for row in logits],
        "layer_last_rms": fwd.norms,
        "layer_seconds": timings,
    }
    if args.mtp:
        for tag, hin in (("post", h), ("pre", h_pre)):
            ml, chained = fwd.mtp(tokens, hin, chain=tag == "post")
            if ml is None:
                break
            np.save(args.out / f"mtp_logits_{tag}.npy", ml)
            if chained is not None:
                np.save(args.out / "mtp_logits_chain.npy", chained)
            # the draft at pair p predicts token p+2; compare with the trunk's own next-token choice there
            trunk = logits.argmax(1)[1:]
            draft = ml.argmax(1)
            report[f"mtp_{tag}"] = {
                "top1": draft.tolist(),
                "agree_with_trunk": float(np.mean(draft == trunk)),
                "agree_with_prompt": float(np.mean(draft[:-1] == tokens[2:]))
                if len(tokens) > 2
                else None,
            }
    report["seconds"] = time.time() - t0
    (args.out / "reference.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("top5", "seconds")})[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
