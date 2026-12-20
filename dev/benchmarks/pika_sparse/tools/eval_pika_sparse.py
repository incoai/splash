#!/usr/bin/env python3
"""Quantitative + visual comparison between Pika-6 Dense reference MP4 and Sparse candidate MP4."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,nb_frames,r_frame_rate",
        "-of",
        "json",
        str(path),
    ]
    info = json.loads(subprocess.check_output(cmd, text=True))
    s = info["streams"][0]
    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "nb_frames": s.get("nb_frames"),
    }


def read_rgb_frames(path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    n = len(raw) // (width * height * 3)
    return np.frombuffer(raw[: n * width * height * 3], dtype=np.uint8).reshape(
        n, height, width, 3
    )


def read_audio_f32(path: Path, sr: int = 32000) -> np.ndarray | None:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        str(sr),
        "-",
    ]
    try:
        raw = subprocess.check_output(cmd)
    except subprocess.CalledProcessError:
        return None
    if not raw:
        return None
    return np.frombuffer(raw, dtype=np.float32)


def psnr_frame(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0**2) / mse)


def ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    # Fast block-averaged luminance SSIM (8x8 non-overlapping patches)
    ya = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    yb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    h = (ya.shape[0] // 8) * 8
    w = (ya.shape[1] // 8) * 8
    ya = ya[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    yb = yb[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu_a = ya.mean(axis=1)
    mu_b = yb.mean(axis=1)
    va = ya.var(axis=1)
    vb = yb.var(axis=1)
    cov = ((ya - mu_a[:, None]) * (yb - mu_b[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (va + vb + c2)
    return float(np.mean(num / den))


def save_strip(ref: np.ndarray, cand: np.ndarray, out_png: Path, label: str) -> None:
    n = len(ref)
    idxs = [0, n // 4, n // 2, (3 * n) // 4, n - 1]
    scale = 2
    h, w = ref.shape[1] // scale, ref.shape[2] // scale
    canvas = Image.new("RGB", (w * len(idxs), h * 3 + 24), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 4),
        f"Row1: Dense Ref | Row2: {label} | Row3: 4x |Diff|",
        fill=(240, 240, 240),
    )
    for col, idx in enumerate(idxs):
        r = Image.fromarray(ref[idx]).resize((w, h), Image.Resampling.BILINEAR)
        c = Image.fromarray(cand[idx]).resize((w, h), Image.Resampling.BILINEAR)
        diff = np.clip(
            np.abs(ref[idx].astype(np.int16) - cand[idx].astype(np.int16)) * 4, 0, 255
        ).astype(np.uint8)
        d = Image.fromarray(diff).resize((w, h), Image.Resampling.BILINEAR)
        canvas.paste(r, (col * w, 24))
        canvas.paste(c, (col * w, 24 + h))
        canvas.paste(d, (col * w, 24 + 2 * h))
    canvas.save(out_png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("cand", type=Path)
    ap.add_argument("--label", default="Sparse")
    ap.add_argument("--strip", type=Path, default=None)
    ap.add_argument("--first-frame", type=Path, default=None)
    ap.add_argument("--last-frame", type=Path, default=None)
    args = ap.parse_args()

    p_ref = probe_video(args.ref)
    p_cand = probe_video(args.cand)
    if (p_ref["width"], p_ref["height"]) != (p_cand["width"], p_cand["height"]):
        print(f"ERROR: size mismatch {p_ref} vs {p_cand}", file=sys.stderr)
        return 1

    ref = read_rgb_frames(args.ref, p_ref["width"], p_ref["height"])
    cand = read_rgb_frames(args.cand, p_cand["width"], p_cand["height"])
    if not len(ref) or len(ref) != len(cand):
        print(
            f"ERROR: frame count mismatch or empty clip ({len(ref)}, {len(cand)})",
            file=sys.stderr,
        )
        return 1
    n = len(ref)
    psnrs = [psnr_frame(ref[i], cand[i]) for i in range(n)]
    ssims = [ssim_luma(ref[i], cand[i]) for i in range(n)]

    print(
        f"Frames: ref={len(ref)} cand={len(cand)} compared={n} ({p_ref['width']}x{p_ref['height']})"
    )
    print(
        f"Video PSNR (dB): mean={np.mean(psnrs):.2f}  min={np.min(psnrs):.2f}  "
        f"f0={psnrs[0]:.2f}  fmid={psnrs[n // 2]:.2f}  flast={psnrs[-1]:.2f}"
    )
    print(
        f"Video SSIM:      mean={np.mean(ssims):.4f}  min={np.min(ssims):.4f}  "
        f"f0={ssims[0]:.4f}  fmid={ssims[n // 2]:.4f}  flast={ssims[-1]:.4f}"
    )

    aref = read_audio_f32(args.ref)
    acand = read_audio_f32(args.cand)
    if aref is not None and acand is not None:
        m = min(len(aref), len(acand))
        a, b = aref[:m].astype(np.float64), acand[:m].astype(np.float64)
        corr = (
            float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else 0.0
        )
        sig = float(np.mean(a**2))
        err = float(np.mean((a - b) ** 2))
        snr = 10.0 * math.log10(sig / err) if err > 0 and sig > 0 else float("inf")
        print(
            f"Audio (32k stereo, {m} samples): pearson_r={corr:.4f}  SNR={snr:.2f} dB"
        )

    if args.first_frame:
        ff = np.asarray(Image.open(args.first_frame).convert("RGB"))
        print(
            f"Keyframe First PSNR: ref={psnr_frame(ff, ref[0]):.2f} dB  cand={psnr_frame(ff, cand[0]):.2f} dB  "
            f"(delta={psnr_frame(ff, cand[0]) - psnr_frame(ff, ref[0]):+.2f} dB)"
        )
    if args.last_frame:
        lf = np.asarray(Image.open(args.last_frame).convert("RGB"))
        print(
            f"Keyframe Last  PSNR: ref={psnr_frame(lf, ref[-1]):.2f} dB  cand={psnr_frame(lf, cand[-1]):.2f} dB  "
            f"(delta={psnr_frame(lf, cand[-1]) - psnr_frame(lf, ref[-1]):+.2f} dB)"
        )

    if args.strip:
        args.strip.parent.mkdir(parents=True, exist_ok=True)
        save_strip(ref, cand, args.strip, args.label)
        print(f"Saved visual strip: {args.strip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
