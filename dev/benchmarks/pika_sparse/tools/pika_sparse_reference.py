"""Inference-only PyTorch reference for Pika-6 policy B. See H200_REFERENCE.md."""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


def _policy():
    # Only the sparse policy is shared with the archived Mac experiment.
    source = (
        Path(__file__).resolve().parents[1] / "experiments/2026-12-14-m4-480p/B.json"
    )
    raw = json.loads(source.read_text())["config"]
    minimum, *fields = raw.split(",")
    p = {
        k: float(v) if k in ("tau", "max_sparsity") else int(v)
        for k, v in (s.split("=") for s in fields)
    }
    required = {
        "tau",
        "max_sparsity",
        "dense_steps",
        "dense_head",
        "dense_tail",
        "dense_qkfix",
        "local_t",
        "local_hw",
        "residual",
    }
    if (
        set(p) != required
        or len(fields) != len(required)
        or p["residual"] != 1
        or p["dense_qkfix"] != 1
        or min(p["local_t"], p["local_hw"]) < 0
        or not 0 < float(minimum) <= p["max_sparsity"] < 1
    ):
        raise ValueError(f"Unsupported Pika-6 B policy: {raw}")
    return dict(p, min_sparsity=float(minimum))


class PikaSparseReference:
    """One packed sequence layout per instance. All indices are zero based."""

    def __init__(self, grid, prefix_rows, *, device="cpu"):
        self.p = p = _policy()
        self.grid = tuple(grid)
        if len(self.grid) != 3 or min(self.grid) < 1 or prefix_rows < 0:
            raise ValueError(
                "Expected positive latent (F, H, W) and nonnegative prefix_rows"
            )
        self.prefix_rows = prefix_rows
        self.tiles = tuple((n + 3) // 4 for n in self.grid)
        self.n = math.prod(self.tiles)
        self.padding = (0, 0) + tuple(
            x for n in reversed(self.grid) for x in (0, -n % 4)
        )

        # VsaTable.mm: the last cube on each axis can be partial.
        t, h, w = [torch.arange(n, device=device) // 4 for n in self.grid]
        self.row_tile = (
            (t[:, None, None] * self.tiles[1] + h[:, None]) * self.tiles[2] + w
        ).flatten()
        self.count = torch.bincount(self.row_tile, minlength=self.n).float()
        self.log_count = self.count.log()
        coords = torch.cartesian_prod(
            *(torch.arange(n, device=device) for n in self.tiles)
        )
        radii = (p["local_t"], p["local_hw"], p["local_hw"])
        self.local = ((coords[:, None] - coords).abs() <= coords.new_tensor(radii)).all(
            -1
        )
        floor = math.prod(min(n, 2 * r + 1) for n, r in zip(self.tiles, radii))
        self.min_keep = max(floor, math.ceil((1 - p["max_sparsity"]) * self.n))
        self.max_keep = max(floor, math.ceil((1 - p["min_sparsity"]) * self.n))

    def is_dense(self, step, block):
        if not (0 <= step < 6 and 0 <= block < 50):
            raise ValueError("Pika-6 requires step 0..5, block 0..49")
        return (
            step < self.p["dense_steps"]
            or block < self.p["dense_head"]
            or block >= 50 - self.p["dense_tail"]
            or block in (45, 48, 49)
        )

    def _pool(self, x):
        b, h, _, d = x.shape
        t, y, w = self.tiles
        video = x[:, :, self.prefix_rows :].reshape(b, h, *self.grid, d)
        cubes = F.pad(video, self.padding).reshape(b, h, t, 4, y, 4, w, 4, d)
        sums = cubes.sum((3, 5, 7), dtype=torch.float32)
        return sums.reshape(b, h, self.n, d) / self.count[:, None]

    def route(self, scores):
        """Raw video-only scores [..., V, V] -> bool selected tile pairs."""
        if scores.shape[-2:] != (self.n, self.n):
            raise ValueError("Expected one score per pair of video tiles")
        scores = scores.float()
        mean = scores.mean(-1, keepdim=True)
        sigma = (scores - mean).square().mean(-1, keepdim=True).sqrt()
        constant = (scores == scores[..., :1]).all(-1, keepdim=True)
        passed = self.local | constant | (scores >= mean + self.p["tau"] * sigma)
        k = passed.sum(-1, keepdim=True).clamp(self.min_keep, self.max_keep)
        # For in-range rows this returns the threshold set itself. For clamped
        # rows the full local neighborhood wins, then higher scores, then lower IDs.
        order = scores.masked_fill(self.local, torch.inf).argsort(
            dim=-1, descending=True, stable=True
        )
        take = torch.arange(self.n, device=scores.device) < k
        return torch.zeros_like(passed).scatter_(-1, order, take)

    @torch.no_grad()
    def __call__(self, q, k, v, *, step, block, fine_qk=None, chunk=128):
        """Return [batch, heads, tokens, dim], or None to keep a protected Ct call.

        q/k are post-RoPE, before attention quantization. Optional fine_qk holds
        dequantized Q and dequantized *centered* K from the Ct attention path.
        """
        if self.is_dense(step, block):
            return None
        if (
            q.ndim != 4
            or q.size(-2) != self.prefix_rows + self.row_tile.numel()
            or chunk < 1
        ):
            raise ValueError(
                "Check packed sequence length, layout and query chunk size"
            )
        fq, fk = (q, k) if fine_qk is None else fine_qk
        for x in (q, k, v, fq, fk):
            if (
                x.shape != q.shape
                or x.device != self.row_tile.device
                or not x.is_floating_point()
            ):
                raise ValueError(
                    "All inputs must be floating point with matching shapes and device"
                )
        with torch.autocast(device_type=q.device.type, enabled=False):
            return self._attention(q, k, v, fq, fk, fine_qk is not None, chunk)

    def _attention(self, q, k, v, fq, fk, centered, chunk):
        scale = q.size(-1) ** -0.5
        pq, pk, pv = self._pool(q), self._pool(k), self._pool(v)
        keep = self.route((pq @ pk.transpose(-1, -2)) * scale)
        mu = k.mean(-2, keepdim=True, dtype=torch.float32)
        fine_k = (fk.float() if centered else fk.float() - mu).transpose(-1, -2)
        coarse_k = (pk - mu).transpose(-1, -2)
        values = v.float()
        out = torch.empty_like(q)
        start = self.prefix_rows
        # Query chunks bound temporary storage. Prefix queries see every token.
        for i in range(0, start, chunk):
            rows = slice(i, min(i + chunk, start))
            scores = (fq[:, :, rows].float() @ fine_k) * scale
            out[:, :, rows] = scores.softmax(-1) @ values
        for i in range(0, self.row_tile.numel(), chunk):
            rows = slice(start + i, start + i + chunk)
            kept = keep.index_select(-2, self.row_tile[i : i + chunk])
            fine = (fq[:, :, rows].float() @ fine_k) * scale
            fine[..., start:].masked_fill_(
                ~kept.index_select(-1, self.row_tile), -torch.inf
            )
            # One centroid per skipped tile. Joint softmax is equivalent to LSE
            # merging the two branches; the tile's true cardinality is its mass.
            residual = (q[:, :, rows].float() @ coarse_k) * scale + self.log_count
            residual.masked_fill_(kept, -torch.inf)
            probs = torch.cat((fine, residual), dim=-1).softmax(-1)
            out[:, :, rows] = (
                probs[..., : -self.n] @ values + probs[..., -self.n :] @ pv
            )
        return out
