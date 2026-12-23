"""The denoiser's steps, as a generation's request to the engine lists them:
the noise levels each goes from and to, 1 all noise and 0 none, of the picture
and of its sound, and the weights of the denoiser's output heads."""

import json
import math
from statistics import NormalDist

# The levels of a schedule that goes by the size start and end this far from all
# noise and none, by their log odds.
MOST_ODDS, LEAST_ODDS = 9.0, -7.5


def adapter_steps(adapter):
    """The steps of a model's adapter (install/generation_models.py SpeedAdapter)."""
    levels = (*adapter.levels, 0.0)
    return _steps(
        [_shifted(level, adapter.video_shift) for level in levels],
        [_shifted(level, adapter.audio_shift) for level in levels],
    )


def listed_steps(levels):
    """The steps from one of a picture model's levels to the next, and from the
    last to none."""
    levels = (*levels, 0.0)
    return _steps(levels, levels)


def scheduled_steps(schedule, size):
    """The steps of a schedule (install/generation_models.py Schedule) for a picture of this
    size: from each of its levels, evenly spaced quantiles of the log odds, to the
    next, and from the last to none."""
    mean = schedule.mean + schedule.growth * math.log(math.prod(size) / 512**2)
    odds = NormalDist(mean, schedule.deviation)
    # The first quantile, of 1, is infinitely far.
    quantiles = (1 - step / schedule.steps for step in range(1, schedule.steps))
    logs = [MOST_ODDS, *(odds.inv_cdf(quantile) for quantile in quantiles)]
    held = (max(LEAST_ODDS, min(MOST_ODDS, log)) for log in logs)
    return listed_steps([1 / (1 + math.exp(-log)) for log in held])


def stated_steps(denoiser):
    """The steps the file of a picture model's denoiser states, which has an
    output head for each."""
    from safetensors import safe_open

    with safe_open(denoiser, framework="np") as file:
        config = json.loads(file.metadata()["config"])
    levels = config["transformer"]["pdd_sigmas"]
    return _steps(levels, levels, heads=len(levels) - 1)


def _shifted(level, shift):
    """A noise level moved towards noise: shift times its odds."""
    return shift * level / (1 + (shift - 1) * level)


def _steps(video, audio, heads=1):
    """The steps between consecutive levels. The first of the heads is whole,
    each other what its own step adds to it."""
    return [
        {
            "sigma": video[step],
            "next": video[step + 1],
            "audio_sigma": audio[step],
            "audio_next": audio[step + 1],
            "heads": [1.0] + [float(head == step) for head in range(1, heads)],
        }
        for step in range(len(video) - 1)
    ]
