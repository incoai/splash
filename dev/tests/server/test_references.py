"""The files of `splash generate --reference` (server/references.py): the size,
the frames and the sound the models' makers have of each, against what their
own code gives, the limits, and what macOS decodes of a phone's files, the
videos by the engine binary. dev/tests/fixtures/videos/sound.mov is a clip shown
turned a quarter, which dev/tools/write_test_clip.mm wrote and FFmpeg gave a
tone on the left side alone:

    write-test-clip clip.mov --codec hevc --size 160x96 --fps 30 --seconds 3 --turns 1
    ffmpeg -i clip.mov -f lavfi -i 'aevalsrc=0.5*sin(880*PI*t)|0:s=48000:d=3' \
        -map 0:v -map 1:a -c:v copy -c:a aac -b:a 32k sound.mov

elsewhere.mov is the head alone of a movie, written with AVMutableMovie, whose
sound is in the sound.mov beside it.
"""

import itertools
import subprocess
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from dev.tests.generation_fixtures import (
    BINARY,
    STEREO,
    frame_times,
    heic,
    large_photo,
    likeness_reduced,
    png,
    sips,
    stand_in_video,
    write_wav,
)
from dev.tests.server.test_images import photo_bytes, with_header_size
from dev.tests.server.test_muse_glimmer_videos import CLIPS, clip_index
from install.models import ModelError
from server import references, video_worker
from server.errors import APIError

SMALL, LARGE = (832, 480), (1344, 768)


class ReferencesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def video(self, total, fps, size=(64, 36), output=SMALL, length=362):
        """The reference a video of so many frames becomes."""
        path = self.root / "clip.mov"
        path.touch()
        with stand_in_video({path: (total, fps)}, size):
            [reference] = references.for_video([path], output, length)
        return reference

    def refusal(self, read, *arguments):
        with self.assertRaises(ModelError) as refused:
            list(read(*arguments))
        return str(refused.exception)


class SizeTest(ReferencesTest):
    def test_a_video_keeps_its_shape_on_the_outputs_tier(self):
        """The sizes Pika lists for each tier and shape."""
        for output, size, expected in (
            (SMALL, (1920, 1080), (832, 480)),
            (SMALL, (1080, 1920), (480, 832)),
            (SMALL, (2520, 1080), (960, 416)),
            (SMALL, (720, 480), (704, 480)),
            (SMALL, (640, 480), (640, 480)),
            (SMALL, (1080, 1350), (480, 608)),
            (SMALL, (64, 64), (480, 480)),
            ((416, 960), (1920, 1080), (832, 480)),
            ((960, 544), (1920, 1080), (960, 544)),
            (LARGE, (1920, 1080), (1344, 768)),
            (LARGE, (1080, 2520), (672, 1536)),
            (LARGE, (3000, 2000), (1152, 768)),
            ((992, 1024), (640, 480), (1024, 768)),
        ):
            with self.subTest(output=output, size=size):
                video = self.video(2, 1, size, output).frames
                self.assertEqual((video.width, video.height), expected)

    def test_a_picture_beside_a_video_has_a_shorter_side_of_1024_or_2048(self):
        path = png(self.root / "a.png", (1080, 1350))
        for output, expected in (
            (SMALL, (1024, 1280)),
            ((960, 544), (1024, 1280)),
            (LARGE, (2048, 2560)),
        ):
            with self.subTest(output=output):
                [picture] = references.for_video([path], output, 124)
                frames = picture.frames
                self.assertEqual((frames.width, frames.height), expected)
                # Both encoders have the same pixels.
                self.assertEqual(picture.shown, ("<Picture 1>: ", frames))

    def test_an_edited_picture_is_read_at_1024_and_kept_up_to_2048(self):
        for size, kept, read in (
            ((3024, 4032), (2048, 2720), (1024, 1376)),
            ((1920, 1080), (1920, 1056), (1824, 1024)),
            ((720, 1280), (1024, 1824), (1024, 1824)),
            ((1080, 1350), (1056, 1344), (1024, 1280)),
            ((4000, 1000), (4096, 1024), (4096, 1024)),
        ):
            with self.subTest(size=size):
                [picture] = references.for_minimax_picture(
                    [png(self.root / "a.png", size)]
                )
                label, copy = picture.shown
                self.assertEqual(label, "Picture 1: ")
                self.assertEqual((copy.width, copy.height), read)
                frames = picture.frames
                self.assertEqual((frames.width, frames.height), kept)
                self.assertEqual(picture.size, size)

    def test_qwens_encoders_have_a_picture_of_any_shape_in_a_megapixel(self):
        """The sizes the makers' rule gives."""
        for size, taken in (
            ((1600, 900), (1376, 768)),
            ((3000, 4000), (896, 1184)),
            ((333, 777), (672, 1568)),
            ((64, 64), (1024, 1024)),
            ((6000, 300), (4576, 224)),
        ):
            with self.subTest(size=size):
                [picture] = references.for_qwen_picture(
                    [png(self.root / "a.png", size)]
                )
                label, copy = picture.shown
                self.assertEqual((label, picture.labels), ("<image1>", ("<image1>",)))
                for frames, channels in ((copy, 3), (picture.frames, 4)):
                    self.assertEqual((frames.width, frames.height), taken)
                    self.assertEqual(frames.channels, channels)

    def test_ideograms_denoiser_has_a_picture_in_whole_squares_of_its_own_size(self):
        """The sizes that the release's pipeline gives."""
        for size, had, shown in (
            ((610, 590), (608, 576), (610, 590)),
            ((1024, 256), (1024, 256), (1024, 256)),
            ((3000, 1000), (2976, 992), (1024, 341)),
            ((6000, 5000), (4480, 3712), (1024, 853)),
        ):
            with self.subTest(size=size):
                [picture] = references.for_ideogram_picture(
                    [png(self.root / "a.png", size)]
                )
                self.assertEqual((picture.labels, picture.shown), (("image 1",), ()))
                for frames, expected in (
                    (picture.frames, had),
                    (picture.whole, size),
                    (picture.picture, shown),
                ):
                    self.assertEqual((frames.width, frames.height), expected)
                    self.assertEqual(frames.channels, 3)

    def test_no_colour_comes_out_of_what_is_transparent(self):
        path = self.root / "a.png"
        image = Image.new("RGBA", (300, 300), (0, 0, 255, 0))
        image.paste((255, 0, 0, 255), (0, 0, 150, 300))
        image.save(path)
        [qwen] = references.for_qwen_picture([path])
        [picture] = references.for_minimax_picture([path])
        [beside_a_video] = references.for_video([path], SMALL, 124)
        for frames in (
            qwen.shown[1],
            picture.shown[1],
            picture.frames,
            beside_a_video.shown[1],
            beside_a_video.frames,
        ):
            self.assertEqual((frames.width, frames.channels), (1024, 3))
            pixels = np.frombuffer(*frames.pixels, np.uint8).reshape(-1, 3)
            # Red, white and what lies between them.
            self.assertGreater(pixels[:, 0].min(), 250)
            self.assertEqual(pixels[-1].tolist(), [255, 255, 255])

    def test_a_kept_pictures_pixels_are_its_own_from_the_top_left(self):
        noise = np.random.default_rng(0).integers(0, 256, (1050, 1100, 3), np.uint8)
        path = self.root / "a.png"
        Image.fromarray(noise).save(path)
        [picture] = references.for_minimax_picture([path])
        self.assertEqual(picture.frames.pixels, (noise[:1024, :1088].tobytes(),))

    def test_an_edit_is_of_the_pictures_shape(self):
        for size, edited in (
            ((1024, 1024), (2048, 2048)),
            ((3024, 4032), (1760, 2368)),
            ((1920, 1080), (2720, 1536)),
        ):
            self.assertEqual(references.size_in_shape(size, 2048**2), edited)


class VideoTest(ReferencesTest):
    def test_a_video_is_shown_at_24_frames_a_second(self):
        """Each frame from the nearest 24th until the next one's, as FFmpeg's
        fps filter has them."""
        for total, fps, starts, shown in (
            (72, 24, list(range(12)), 72),
            (90, 30, [0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14], 72),
            (180, 60, [1, 3, 6, 8, 11, 13, 16, 18, 21, 23, 26, 28], 72),
            (30, 10, [0, 0, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4], 72),
            (75, 25, list(range(12)), 72),
            (90, 30000 / 1001, [0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14], 72),
        ):
            with self.subTest(fps=fps):
                frames = references._at_rate(frame_times(total, fps, 16), total, 362)
                self.assertEqual((frames[:12], len(frames)), (starts, shown))
                cut = references._at_rate(frame_times(total, fps, 1), total, 10)
                self.assertEqual(cut, starts[:10])

    def test_a_frame_is_shown_at_its_time_whatever_the_rate(self):
        """As a screen recording's come: 30 a second, then 10, and one that stays."""
        times = [frame / 30 for frame in range(15)] + [0.5, 0.6, 0.7, 1.7]
        frames = references._at_rate(times, 18, 362)
        self.assertEqual(frames[11:], [14] + [15] * 2 + [16] * 3 + [17] * 24)

    def test_the_denoiser_has_17_n_and_5_of_them_up_to_the_outputs(self):
        for total, length, frames in (
            (48, 362, 39),
            (124, 362, 124),
            (240, 124, 124),
            (360, 362, 345),
        ):
            with self.subTest(total=total, length=length):
                video = self.video(total, 24, length=length)
                self.assertEqual(len(video.frames.pixels), frames)
                first = [rgb[0] for rgb in video.frames.pixels]
                self.assertEqual(first, [index % 256 for index in range(frames)])

    def test_the_text_encoder_reads_two_a_second_in_timed_pairs(self):
        label, *shown = self.video(240, 24, length=124).shown
        self.assertEqual(label, "<Video 1>: ")
        self.assertEqual(
            shown[::2], [f"<{time} seconds>" for time in (0.2, 1.2, 2.2, 3.2, 4.2, 5.0)]
        )
        pairs = [tuple(rgb[0] for rgb in pair.pixels) for pair in shown[1::2]]
        self.assertEqual(
            pairs, [(0, 12), (24, 36), (48, 60), (72, 84), (96, 108), (120, 120)]
        )
        # Of all that is shown, not of the frames the denoiser has: 47 to its 39.
        shown = self.video(47, 24).shown
        self.assertEqual([len(shown), shown[3]], [5, "<1.2 seconds>"])

    def test_the_text_encoder_reads_a_long_video_smaller(self):
        for seconds, size in ((12, LARGE), (13, (1280, 736)), (15, (1184, 672))):
            with self.subTest(seconds=seconds):
                video = self.video(seconds, 1, output=LARGE)
                copy = video.shown[2]
                self.assertEqual((copy.width, copy.height), size)
                self.assertEqual((video.frames.width, video.frames.height), LARGE)


@unittest.skipUnless(BINARY.exists(), "the engine binary is not built")
class SoundTest(ReferencesTest):
    def loudness(self, tones, *options):
        path = self.root / "a.caf"
        wav = write_wav(self.root / "a.wav", 2, tones)
        command = ["/usr/bin/afconvert", "-f", "caff", "-d", "LEI16", *options]
        subprocess.run([*command, str(wav), str(path)], check=True)
        seconds, sound = references._read_sound(path, 48_000, counted=True)
        self.assertAlmostEqual(seconds, 2, places=3)
        sound = np.frombuffer(sound, "<f4").reshape(-1, 2)
        self.assertEqual(len(sound), 48_000)
        return np.abs(sound[1000:-1000]).max(0)

    def test_a_sound_is_stereo_at_32_khz(self):
        np.testing.assert_allclose(self.loudness(STEREO), STEREO, atol=0.01)
        np.testing.assert_allclose(self.loudness([0.5]), [0.5, 0.5], atol=0.01)

    def test_the_sandbox_has_what_each_codec_asks_for(self):
        for codec in ("aac", "alac", "flac", "ima4", "ulaw"):
            with self.subTest(codec=codec):
                loudness = self.loudness(STEREO, "-d", codec)
                np.testing.assert_allclose(loudness, STEREO, atol=0.02)

    def test_a_movie_whose_sound_is_in_another_file_is_refused(self):
        seconds, _ = references._read_sound(CLIPS / "sound.mov", 1, counted=True)
        self.assertAlmostEqual(seconds, 3, places=2)
        with self.assertRaisesRegex(ModelError, "its samples in another file"):
            references._read_sound(CLIPS / "elsewhere.mov", 1)

    def test_a_video_cut_short_keeps_the_sound_it_still_holds(self):
        """As a download that stopped leaves one: its header is of all of it."""
        path = self.root / "a.mov"
        wav = write_wav(self.root / "a.wav", 12, STEREO)
        command = ["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", str(wav), str(path)]
        subprocess.run(command, check=True)
        whole = path.read_bytes()
        with stand_in_video({path: (56, 24)}):
            sounds = []
            for kept in (len(whole), len(whole) * 7 // 10):
                path.write_bytes(whole[:kept])
                [video] = references.for_video([path], SMALL, 56)
                sounds.append(np.frombuffer(video.sound, "<f4"))
            np.testing.assert_allclose(*sounds, atol=1e-6)
            path.write_bytes(whole[: len(whole) // 10])
            refused = self.refusal(references.for_video, [path], SMALL, 56)
        self.assertIn(f"the sound of {path} cannot be read: the sound cannot", refused)
        self.assertIn("the file may be damaged or incomplete", refused)
        # A sound is held to what it lasts, which only its end tells.
        with self.assertRaises(ModelError):
            references._read_sound(path, 1, counted=True)

    def test_a_films_voices_are_kept(self):
        # On the third of its six channels, the centre one.
        left, right = self.loudness([0, 0, 0.5, 0, 0, 0], "-l", "MPEG_5_1_A")
        self.assertGreater(left, 0.1)
        self.assertAlmostEqual(left, right, places=3)

    def test_a_sound_is_cut_to_the_video_made(self):
        files = [
            png(self.root / "a.png", (64, 64)),
            write_wav(self.root / "a.wav", 5, STEREO),
        ]
        _, sound = references.for_video(files, SMALL, 39)
        self.assertEqual(len(sound.sound), 52_000 * 2 * 4)
        self.assertEqual(sound.shown, ("<Audio 1>: ",))
        self.assertEqual(sound.frames, references.Frames())


class LimitTest(ReferencesTest):
    @unittest.skipUnless(BINARY.exists(), "the engine binary is not built")
    def test_what_the_video_model_does_not_take_is_refused(self):
        picture = png(self.root / "a.png", (64, 64))
        long = png(self.root / "long.png", (260, 64))
        small = png(self.root / "small.png", (31, 31))
        damaged = self.root / "damaged.png"
        damaged.write_bytes(picture.read_bytes()[:60])
        text = self.root / "a.txt"
        text.write_text("no picture")
        sounds = {
            seconds: write_wav(self.root / f"{seconds}.wav", seconds, [0.5], 8000)
            for seconds in (1.9, 2, 5.1, 15.08, 15.2)
        }
        videos = {
            self.root / f"{seconds}.mov": (round(seconds * 24), 24)
            for seconds in (1, 2, 8, 16)
        }
        for path in videos:
            path.touch()
        one, two, eight, sixteen = videos
        for files, said in (
            ([picture] * 13, "13 references are given: the model takes 12"),
            ([picture] * 10, f"{picture} is one image too many: the model takes 9"),
            ([two] * 4, f"{two} is one video too many: the model takes 3"),
            (
                [picture, *[sounds[2]] * 4],
                f"{sounds[2]} is one sound too many: the model takes 3",
            ),
            ([one], f"{one} lasts 1.0 seconds: a video must last from 2 to 15"),
            ([sixteen], f"{sixteen} lasts 16.0 seconds: a video must last from 2 to"),
            ([eight, eight], f"with {eight} the videos last 16.0 seconds: together"),
            ([picture, sounds[1.9]], "lasts 1.9 seconds: a sound must last from 2 to"),
            ([picture, sounds[15.2]], "lasts 15.2 seconds: a sound must last"),
            ([picture, *[sounds[5.1]] * 3], "the sounds last 15.3 seconds: together"),
            ([sounds[2]], f"{sounds[2]} is a sound: the model takes one beside a"),
            ([long], f"{long} is 260x64: a side must be at least 32 pixels and at"),
            ([small], f"{small} is 31x31: a side must be at least 32 pixels"),
            ([damaged], f"{damaged} cannot be read: it may be damaged or incomplete"),
            ([text], f"{text} is no image, video or sound that macOS reads"),
        ):
            with self.subTest(said=said), stand_in_video(videos):
                refused = self.refusal(references.for_video, files, SMALL, 124)
                self.assertIn(said, refused)
        # What the model or an encoder adds to 15 seconds is not held against it.
        with stand_in_video(videos):
            given = [picture] * 7 + [two] * 2 + [sounds[15.08]]
            self.assertEqual(len([*references.for_video(given, SMALL, 124)]), 10)

    def test_a_videos_shape_is_held_to_the_same(self):
        for size in ((260, 64), (64, 16)):
            refused = self.refusal(self.video, 48, 24, size)
            self.assertIn(f"clip.mov is {size[0]}x{size[1]}: a side must be", refused)

    def test_a_videos_own_failure_is_told(self):
        """Not that the file is no image, once it is a video."""
        path = self.root / "a.mov"
        path.touch()

        def damaged(binary, path, seconds, choose, take):
            choose(48, 24, frame_times(48, 24, seconds))
            raise APIError(400, "video could not be decoded: it ends before frame 9")

        def too_large(binary, path, seconds, choose, take):
            choose(48, 24, frame_times(48, 24, seconds))
            raise APIError(400, "video processing exceeded the memory limit")

        def unavailable(binary, path, seconds, choose, take):
            raise APIError(503, "video decoder could not start")

        for decoder, said in (
            (
                damaged,
                "it ends before frame 9; it may be damaged or incomplete, or need "
                "converting to an H.264 or HEVC file",
            ),
            (too_large, "video processing exceeded the memory limit"),
            (unavailable, "video decoder could not start"),
        ):
            with mock.patch.object(video_worker, "file_frames", decoder):
                refused = self.refusal(references.for_video, [path], SMALL, 124)
            self.assertEqual(refused, f"{path}: {said}")

    def test_a_videos_sound_that_cannot_be_read_is_told(self):
        path = self.root / "a.mov"
        path.write_text("no sound")
        with stand_in_video({path: (48, 24)}):
            refused = self.refusal(references.for_video, [path], SMALL, 124)
        self.assertIn(f"the sound of {path} cannot be read: the file", refused)

    def test_what_the_picture_models_do_not_take_is_refused(self):
        picture = png(self.root / "a.png", (64, 64))
        sound = write_wav(self.root / "a.wav", 2, STEREO)
        long = png(self.root / "long.png", (64, 260))
        strip = png(self.root / "strip.png", (3000, 10))
        minimax, qwen = references.for_minimax_picture, references.for_qwen_picture
        ideogram = references.for_ideogram_picture
        banner = png(self.root / "banner.png", (1700, 260))
        large = png(self.root / "large.png", (2720, 2720))
        for read, files, said in (
            (minimax, [picture] * 17, "17 references are given: the model takes 16"),
            (minimax, [sound], f"{sound} is no image that macOS reads: it may be"),
            (minimax, [long], f"{long} is 64x260: a side must be at least 32 pixels"),
            (qwen, [picture] * 11, "11 references are given: the model takes 10"),
            (qwen, [sound], f"{sound} is no image that macOS reads: it may be"),
            (qwen, [picture, strip], f"{strip} is 3000x10, too long for the model"),
            (ideogram, [sound], f"{sound} is no image that macOS reads: it may be"),
            (ideogram, [long], f"{long} is 64x260: Ideogram takes images with sides"),
            (ideogram, [banner], f"{banner} is 1700x260: Ideogram takes images with"),
            (ideogram, [large] * 4, f"with {large} the images have more than the"),
        ):
            with self.subTest(said=said):
                self.assertIn(said, self.refusal(read, files))


class PhoneTest(ReferencesTest):
    def test_a_large_photo_stays_sharp(self):
        photo = large_photo(self.root / "a.jpg")
        copy = sips(photo, self.root / "a.heic")
        for read, path in (
            (references.for_minimax_picture, photo),
            (references.for_qwen_picture, photo),
            (references.for_qwen_picture, copy),
        ):
            with self.subTest(read=read.__name__, path=path.name):

                def pixels():
                    [picture] = read([path])
                    return picture.frames.pixels[0]

                self.assertGreater(likeness_reduced(pixels), 25)

    def test_a_wide_photo_is_read_at_its_half(self):
        """Even where that is smaller than asked for, as the whole is too large."""
        path = self.root / "a.jpg"
        Image.new("RGB", (10000, 3600)).save(path)
        [picture] = references.for_minimax_picture([path])
        frames = picture.frames
        self.assertEqual((frames.width, frames.height), (4992, 1792))

    def test_a_picture_of_too_many_pixels_is_told_so_alone(self):
        path = self.root / "a.jpg"
        for side in (9800, 15000):
            path.write_bytes(with_header_size(photo_bytes(64, 64), side, side))
            with self.subTest(side=side), warnings.catch_warnings():
                warnings.simplefilter("error")
                refused = self.refusal(references.for_qwen_picture, [path])
                self.assertIn("a PNG or JPEG file of at most 32 megapixels", refused)

    def test_a_transparent_heic_is_over_white(self):
        path = self.root / "a.png"
        Image.new("RGBA", (64, 64)).save(path)
        path = sips(path, self.root / "a.heic")
        [picture] = references.for_minimax_picture([path])
        self.assertEqual(set(*picture.frames.pixels), {255})
        [picture] = references.for_qwen_picture([path])
        self.assertEqual(set(*picture.shown[1].pixels), {255})
        self.assertEqual(set(*picture.frames.pixels), {0})

    def test_a_heic_is_upright(self):
        path = heic(self.root / "a.heic", (1200, 1600))
        [picture] = references.for_minimax_picture([path])
        self.assertEqual(picture.size, (1200, 1600))
        frames = picture.frames
        pixels = np.frombuffer(*frames.pixels, np.uint8)
        pixels = pixels.reshape(frames.height, frames.width, 3).astype(int)
        for row, color in ((100, (255, 0, 0)), (1500, (0, 0, 255))):
            self.assertLess(abs(pixels[row, 600] - color).max(), 16)

    @unittest.skipUnless(BINARY.exists(), "the engine binary is not built")
    def test_videos_are_upright_with_their_sound_if_any(self):
        files = [CLIPS / "sound.mov", CLIPS / "circle.mp4"]
        phone, circle = references.for_video(files, SMALL, 124)
        self.assertEqual(phone.labels, ("<Video 1>", "<Audio 1>"))
        self.assertEqual(phone.shown[:2], ("<Audio 1>: ", "<Video 1>: "))
        self.assertEqual(circle.labels, ("<Video 2>",))
        self.assertEqual((circle.shown[0], circle.sound), ("<Video 2>: ", b""))
        for video, turned, size, shown in (
            (phone, True, (480, 800), [0, 1, 3, 4, 5, 6, 8, 9]),
            (circle, False, (640, 480), [0, 0, 1, 1, 1, 2, 2, 3]),
        ):
            frames = video.frames
            self.assertEqual((frames.width, frames.height), size)
            self.assertEqual(len(frames.pixels), 56)
            found = [
                clip_index(rgb, frames.height, frames.width, turned)
                for rgb in itertools.islice(frames.pixels, 8)
            ]
            self.assertEqual(found, shown)
        sound = np.frombuffer(phone.sound, "<f4").reshape(-1, 2)
        self.assertAlmostEqual(len(sound), 96_000, delta=32)
        left, right = np.sqrt(np.mean(sound**2, axis=0))
        self.assertAlmostEqual(left, 0.5 / 2**0.5, delta=0.01)
        self.assertLess(right, 0.001)

    @unittest.skipUnless(BINARY.exists(), "the engine binary is not built")
    def test_a_sound_is_none_of_the_others(self):
        wav = write_wav(self.root / "a.wav", 3, STEREO)
        m4a = self.root / "a.m4a"
        command = ["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", str(wav), str(m4a)]
        subprocess.run(command, check=True)
        picture = png(self.root / "a.png", (64, 64))
        given = [*references.for_video([m4a, picture, wav], SMALL, 124)]
        self.assertEqual(
            [reference.labels for reference in given],
            [("<Audio 1>",), ("<Picture 1>",), ("<Audio 2>",)],
        )
        sound = np.frombuffer(given[0].sound, "<f4").reshape(-1, 2)
        loudness = np.sqrt(np.mean(sound**2, axis=0))
        np.testing.assert_allclose(loudness, np.array(STEREO) / 2**0.5, atol=0.01)


if __name__ == "__main__":
    unittest.main()
