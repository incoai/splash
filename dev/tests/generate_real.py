"""A real video by the default model of `splash generate`, which installs it
where it is missing (make test-generate-real): a second from one picture through
another to a third, which its frames there must be, and those of its last
preview.
"""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from install import paths
from server import video_worker

SIZE = (320, 192)


def sun(x, y):
    """The sun with its centre there, in a blue sky."""
    image = Image.new("RGB", SIZE, (40, 90, 160))
    ImageDraw.Draw(image).circle((x, y), 40, fill=(240, 190, 60))
    return image


def psnr(pixels, image):
    """How close an image's RGB pixels are to it, in dB."""
    error = np.frombuffer(pixels, np.uint8) - np.asarray(image, float).ravel()
    return 10 * math.log10(255**2 / np.mean(error**2))


class GenerateRealTest(unittest.TestCase):
    def assert_passes(self, video, keyframes, likeness):
        """Check that a video's first, 13th and last frames are the keyframes."""
        seen = []
        shown = video_worker.video_frames(
            paths.BINARY,
            video,
            ".mp4",
            lambda frames, fps: [0, 12, frames - 1],
            lambda index, height, width, rgb: seen.append(((width, height), rgb)),
            math.inf,
        )
        self.assertEqual(shown, [0, 12, 38])
        for (size, pixels), image in zip(seen, keyframes, strict=True):
            self.assertEqual(size, SIZE)
            self.assertGreater(psnr(pixels, image), likeness)

    def test_a_video_goes_from_its_first_frame_through_another_to_its_last(self):
        keyframes = {
            "--first-frame": (sun(80, 60), ""),
            "--keyframe": (sun(160, 60), "=0.5"),
            "--last-frame": (sun(240, 130), ""),
        }
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "sun.mp4"
            arguments = ["The sun crosses a clear blue sky.", "--seed", "7"]
            arguments += ["--size", "320x192", "--seconds", "1", "--output", video]
            arguments += ["--json", "--preview"]
            for flag, (image, time) in keyframes.items():
                path = Path(directory) / f"{flag}.png"
                image.save(path)
                arguments += [flag, f"{path}{time}"]
            command = [sys.executable, "-m", "server.generate", *arguments]
            with subprocess.Popen(
                command, cwd=paths.ROOT, stdout=subprocess.PIPE
            ) as generate:
                for event in map(json.loads, generate.stdout):
                    if event["event"] == "preview":
                        preview = Path(event["file"]).read_bytes()
            self.assertEqual((generate.returncode, event["event"]), (0, "done"), event)
            # It fails for a file without a sound track.
            command = ["/usr/bin/afinfo", video]
            subprocess.run(command, stdout=subprocess.DEVNULL, check=True)
            images = [image for image, _ in keyframes.values()]
            self.assert_passes(video.read_bytes(), images, 25)
        self.assert_passes(preview, images, 20)


if __name__ == "__main__":
    unittest.main()
