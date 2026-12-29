"""One paired text-to-video run using local Pika H3 Flex assets."""

import argparse
import hashlib
import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import av
import numpy as np
import PIL
import torch
from pika_h3.core import geometry
from pika_h3.core.evaluation import sample_evaluation_ladder
from pika_h3.core.sampling import add_noise
from pika_h3.core.schedules import H3SigmaSchedule
from pika_h3.core.vae import H3Decoders, write_mp4
from pika_h3.pipeline import resolve_assets
from PIL import Image

RECIPE = json.loads(Path(__file__).with_name("recipe.json").read_text())
MOVIEGEN = "ae02a4bbebcb55067dbeea369e43d52a4817d57fd0ac223071b9aa236ac027c4"
FL2VA = "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327"
SEED = 0


def prompt_for(data, case):
    if fingerprint(data) != MOVIEGEN:
        raise ValueError("MovieGenVideoBench.txt does not match the pinned file")
    if case not in {f"M{i:03d}" for i in range(1, 101)}:
        raise ValueError("expected M001 through M100")
    lines = data.decode("utf-8").splitlines()
    index = (2 * int(case[1:]) - 1) * len(lines) // 200
    return index + 1, lines[index]


def ladders(sampling, device):
    schedule = H3SigmaSchedule(
        {
            "denoising_step_list": sampling["knots"],
            "video_score_sigma_shift": sampling["video_shift"],
            "audio_score_sigma_shift": sampling["audio_shift"],
        },
        device=device,
    )
    video, audio = (
        torch.tensor(RECIPE[k], device=device, dtype=torch.float32)
        for k in ("video", "audio")
    )
    if (
        sampling["method"] != "renoise"
        or not RECIPE["renoise"]
        or RECIPE["fps"] != geometry.FPS
        or not torch.equal(video, schedule.video_ladder)
        or not torch.equal(audio, schedule.audio_ladder)
    ):
        raise ValueError("Pika schedule and Splash recipe differ")
    return video, audio


def shapes(condition):
    g = condition["geometry"]
    return (
        (
            1,
            g.num_latent_frames,
            geometry.VIDEO_LATENT_CHANNELS,
            g.latent_height,
            g.latent_width,
        ),
        (1, g.num_audio_latents, geometry.AUDIO_EXTERNAL_DIM),
    )


def target_noise(condition, device):
    # Seeds 0 and 1 belong to the draft's initial state and re-noising.
    rng = torch.Generator(device=device).manual_seed(SEED + 2)
    return tuple(
        torch.randn(s, generator=rng, device=device, dtype=torch.float32)
        for s in shapes(condition)
    )


def sample(model, condition, levels, *, clean=None, noise=None):
    video_shape, audio_shape = shapes(condition)
    v, a = levels
    if (clean is None) != (noise is None):
        raise ValueError("refinement needs both the clean state and shared noise")
    state = None
    if clean is not None:
        v, a = v[-2:], a[-2:]
        for pair in (clean, noise):
            if tuple(x.shape for x in pair) != (video_shape, audio_shape):
                raise ValueError("unexpected video or audio shape")
        state = (
            add_noise(clean[0], noise[0], v[:1]),
            add_noise(clean[1], noise[1], a[:1]),
        )
    outputs = sample_evaluation_ladder(
        model,
        conditional_dict=condition,
        video_shape=video_shape,
        audio_shape=audio_shape,
        sigmas_v=v,
        sigmas_a=a,
        seed=SEED,
        device=v.device,
        noise=state,
    )
    for value, shape in zip(outputs, (video_shape, audio_shape), strict=True):
        if value.shape != shape or not torch.isfinite(value).all():
            raise ValueError("invalid latent from sampler")
    return outputs


def interpolate(video, size):
    # Treat latent frames as the batch so only the two spatial axes change.
    return torch.nn.functional.interpolate(
        video[0], size=size, mode="bilinear", align_corners=False
    )[None]


def reencode(decoders, frames):
    x = torch.from_numpy(frames).to(decoders.device, torch.float32)
    x = (x / 255 - x.new_tensor([0.485, 0.456, 0.406])) / x.new_tensor(
        [0.229, 0.224, 0.225]
    )
    posterior = decoders.vae.encode(x.permute(3, 0, 1, 2)[None], return_dict=False)[0]
    # As in the video autoencoder, normalize the mean without another draw.
    z = (posterior.mode().float() - decoders.video_mean) / decoders.video_std
    return z.transpose(1, 2).contiguous()


def read_video(path, size, count, fps):
    width, height = size
    frames = np.empty((count, height, width, 3), dtype=np.uint8)
    with av.open(str(path)) as clip:
        stream = clip.streams.video[0]
        if (
            (stream.width, stream.height) != (width, height)
            or stream.average_rate != fps
            or clip.streams.audio
        ):
            raise ValueError(f"wrong streams or dimensions in {path}")
        for i, frame in zip(range(count), clip.decode(video=0), strict=True):
            if frame.pts is None or frame.pts * frame.time_base * fps != i:
                raise ValueError(f"wrong timestamp at frame {i} of {path}")
            frames[i] = frame.to_ndarray(format="rgb24")
    return frames


def enlarge(frames, size):
    w, h = size
    pixels = np.empty((len(frames), h, w, 3), dtype=np.uint8)
    for i, frame in enumerate(frames):
        pixels[i] = Image.fromarray(frame).resize((w, h), Image.Resampling.LANCZOS)
    return pixels


def luma_blocks(frame):
    h, w, _ = frame.shape
    y = frame @ np.array([0.299, 0.587, 0.114])
    return y.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)


def fidelity(frames, reference):
    """Mean frame PSNR and non-overlapping 8 by 8 luma SSIM."""
    psnr, ssim = [], []
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    for a, b in zip(frames, reference, strict=True):
        mse = np.square(a.astype(np.float64) - b).mean()
        if mse:
            psnr.append(10 * math.log10(255**2 / mse))
        x, y = luma_blocks(a), luma_blocks(b)
        u, v = x.mean(axis=1), y.mean(axis=1)
        cov = ((x - u[:, None]) * (y - v[:, None])).mean(axis=1)
        brightness = (2 * u * v + c1) / (u * u + v * v + c1)
        structure = (2 * cov + c2) / (x.var(axis=1) + y.var(axis=1) + c2)
        ssim.append((brightness * structure).mean())
    return {
        "mean_psnr_db": float(np.mean(psnr)) if len(psnr) == len(frames) else None,
        "exact_frames": len(frames) - len(psnr),
        "mean_ssim": float(np.mean(ssim)),
    }


def fingerprint(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(x).hexdigest()


@contextmanager
def timed(report, stage):
    print(stage, flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        yield
        torch.cuda.synchronize()
    except Exception:
        report["failed_stage"] = stage
        raise
    finally:
        report["stages"][stage] = {
            "seconds": time.perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }


def conditions(base, prompt, policy):
    from pika_h3.core.conditioning import H3ConditionEncoder, Request
    from pika_h3.core.numerics import prepare_conditioning

    encoder = H3ConditionEncoder(str(base), device="cuda", keep_loaded=True)
    inputs = []
    for size in ("draft", "target"):
        width, height = RECIPE[size]
        request = Request(
            task="t2va",
            prompt=prompt,
            height=height,
            width=width,
            num_frames=RECIPE["frames"],
        )
        cond = encoder.encode(request)
        inputs.append(prepare_conditioning(cond, "cuda", policy=policy))
    encoder.free()
    return inputs


def load_model(base, adapter, manifest):
    from pika_h3.core.loader import apply_lora, build_transformer, load_lora_weights
    from pika_h3.core.wrapper import H3DiffusionWrapper

    model = build_transformer(str(base), subfolder=manifest["trunk"])
    apply_lora(
        model,
        rank=manifest["rank"],
        alpha=manifest["alpha"],
        target_modules=manifest.get("target_modules"),
    )
    load_lora_weights(model, str(adapter))
    return H3DiffusionWrapper(model).requires_grad_(False).eval().to("cuda")


@torch.inference_mode()
def compare(model, decoders, inputs, levels, out, report):
    low, high = inputs
    count, fps = RECIPE["frames"], RECIPE["fps"]
    size = RECIPE["target"]
    with timed(report, "draft"):
        draft, audio = sample(model, low, levels)
    with timed(report, "noise"):
        noise = target_noise(high, draft.device)
    report["sha256"] = {
        "draft_video": fingerprint(draft),
        "draft_audio": fingerprint(audio),
        "target_text": fingerprint(high["prompt_embeds"]),
        "target_tags": fingerprint(high["text_token_tags"]),
        "noise_video": fingerprint(noise[0]),
        "noise_audio": fingerprint(noise[1]),
    }
    with timed(report, "round_trip"):
        path = out / "draft.mp4"
        write_mp4(str(path), decoders.decode_video(draft[0]), fps)
        decoded = read_video(path, RECIPE["draft"], count, fps)
    with timed(report, "lanczos"):
        pixels = enlarge(decoded, size)
    del decoded
    report["sha256"]["lanczos_rgb"] = fingerprint(pixels)
    with timed(report, "control_mux"):
        write_mp4(str(out / "lanczos.mp4"), pixels, fps)
    order = ["latent", "reencoded"]
    if int(report["case"][1:]) % 2 == 0:
        order.reverse()
    report["order"] = order
    for method in order:
        with timed(report, method + "_resize"):
            if method == "latent":
                clean = interpolate(draft, noise[0].shape[-2:])
            else:
                clean = reencode(decoders, pixels)
        with timed(report, method + "_step"):
            refined, _ = sample(model, high, levels, clean=(clean, audio), noise=noise)
        path = out / f"{method}.mp4"
        with timed(report, method + "_decode_mux"):
            frames = decoders.decode_video(refined[0])
            write_mp4(str(path), frames, fps)
        del clean, refined, frames
    return pixels


def post_draft_seconds(stages):
    def seconds(*keys):
        return sum(stages[key]["seconds"] for key in keys)

    pixels = seconds("round_trip", "lanczos")

    def refine(method):
        return seconds(
            "noise", method + "_resize", method + "_step", method + "_decode_mux"
        )

    return {
        "lanczos": pixels + seconds("control_mux"),
        "latent": refine("latent"),
        "reencoded": pixels + refine("reencoded"),
    }


def run(args, prompt, report):
    from pika_h3.core.numerics import configure_numerics_backend
    from pika_h3.runtime import validate_runtime

    validate_runtime()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a BF16-capable CUDA device is required")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    report.update(
        gpu=props.name,
        gpu_bytes=props.total_memory,
        torch=torch.__version__,
        cuda=torch.version.cuda,
    )
    with timed(report, "assets"):
        base, adapter, manifest = resolve_assets(args)
        if manifest["sha256"] != FL2VA:
            raise ValueError("expected the FL2VA v1 adapter")
        policy = manifest["numerics_policy"]
        report.update(
            base_manifest=manifest["base"], adapter_sha256=FL2VA, policy=policy
        )
        configure_numerics_backend(policy, runtime="inference")
        levels = ladders(manifest["sampling"], "cuda")
    with timed(report, "conditioning"):
        inputs = conditions(base, prompt, policy)
    with timed(report, "load"):
        model = load_model(base, adapter, manifest)
        decoders = H3Decoders(str(base), device="cuda")
    pixels = compare(model, decoders, inputs, levels, args.output, report)
    report["post_draft_seconds"] = post_draft_seconds(report["stages"])
    del model, decoders, inputs
    torch.cuda.empty_cache()
    report["fidelity_to_lanczos_rgb"] = {}
    with timed(report, "verify_and_score"):
        for name in ("lanczos", "latent", "reencoded"):
            frames = read_video(
                args.output / f"{name}.mp4",
                RECIPE["target"],
                RECIPE["frames"],
                RECIPE["fps"],
            )
            report["fidelity_to_lanczos_rgb"][name] = fidelity(frames, pixels)
            del frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        dest="base_path",
        type=Path,
        required=True,
        help="local MiniMax-H3 directory",
    )
    parser.add_argument(
        "--adapter",
        dest="adapter_path",
        type=Path,
        required=True,
        help="local fl2va directory",
    )
    parser.add_argument(
        "--moviegen", type=Path, required=True, help="MovieGenVideoBench.txt"
    )
    parser.add_argument("--case", default="M074")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.set_defaults(task="t2va")
    args = parser.parse_args()
    for folder in (args.base_path, args.adapter_path):
        if not folder.is_dir():
            parser.error(f"missing local directory: {folder}")
    line, prompt = prompt_for(args.moviegen.read_bytes(), args.case)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "case": args.case,
        "runner_sha256": fingerprint(Path(__file__).read_bytes()),
        "media_versions": {
            "av": av.__version__,
            "pillow": PIL.__version__,
            "numpy": np.__version__,
        },
        "line": line,
        "prompt_sha256": fingerprint(prompt.encode()),
        "draft_seed": SEED,
        "refine_noise_seed": SEED + 2,
        "recipe": RECIPE,
        "complete": False,
        "stages": {},
    }
    start = time.perf_counter()
    try:
        run(args, prompt, report)
        report["complete"] = True
    finally:
        report["wall_seconds"] = time.perf_counter() - start
        report["peak_allocated_bytes"] = max(
            (s["peak_allocated_bytes"] for s in report["stages"].values()), default=None
        )
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
