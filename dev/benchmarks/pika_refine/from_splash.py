"""Print the default text-to-video recipe from a video-enabled Splash checkout."""

import json

from server import denoising, generate


def recipe():
    model = generate.default_model(references=False)
    adapter = model.adapter(model.steps[0])
    steps = denoising.adapter_steps(adapter)
    return {
        "adapter": adapter.file,
        "draft": list(model.size),
        "target": list(model.size_in_shape((16, 9), model.max_pixels)),
        "frames": generate.frame_count(generate.DEFAULT_SECONDS),
        "fps": generate.FRAMES_PER_SECOND,
        "renoise": adapter.renoise,
        "video": [s["sigma"] for s in steps] + [steps[-1]["next"]],
        "audio": [s["audio_sigma"] for s in steps] + [steps[-1]["audio_next"]],
    }


if __name__ == "__main__":
    print(json.dumps(recipe(), indent=2))
