import base64
import contextlib
import io
import json
import os
import signal
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from PIL import Image

from dev.tests.generation_fixtures import (
    IDEOGRAM,
    stand_in_video,
    tokenizer_files,
)
from dev.tests.server_fixtures import (
    FakeRuntime,
    HarnessTestCase,
    ImagePadTokenizer,
    Plan,
    keep_stop_signals,
    wait_until,
)
from install.models import ModelError
from server import generate, rewriting
from server.references import Frames, Reference

# In the form of the texts an installation holds, which Splash may not ship.
PARAMETERS = {
    "reasoning_effort": "xhigh",
    "temperature": 1.0,
    "chat_template_kwargs": {"enable_thinking": True},
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "caption",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "expanded_caption": {"type": "string"},
                    "aspect_ratio": {"type": "string", "enum": ["1:1", "3:2"]},
                },
                "required": ["expanded_caption", "aspect_ratio"],
                "additionalProperties": False,
            },
        },
    },
    "max_tokens": 4096,
}
TEXTS = {
    "request_params.json": json.dumps(PARAMETERS),
    "system_prompt.txt": "Answer in JSON.\n",
    "task_prompt.txt": 'Fill in {{"expanded_caption": ...}}.\nPrompt: {}\n',
    "edit_prompt.txt": 'Fill in {"expanded_caption": ...}.\n',
    "guide.md": "# The guide\n",
    "references.md": "# The guide for references\n",
}
PROMPT = 'a {red} fox beside a sign, "营业中"'
CAPTION = '{"aspect_ratio": "3:2", "expanded_caption": " A red fox. "}'
EDITED = '{"expanded_caption": " A red hat. ", "target_aspect_ratio": "4:3"}'
ELEMENTS = [
    {"type": "obj", "bbox": [1, 2, 3, 4], "desc": "A red fox."},
    {"type": "text", "bbox": [5, 6, 7, 8], "text": "营业中", "desc": "A sign."},
    {"type": "obj", "desc": "Falling snow."},
]
IDEOGRAM_CAPTION = json.dumps(
    {
        "aspect_ratio": "3:2",
        "high_level_description": "A fox beside a sign.",
        "compositional_deconstruction": {"background": "Snow.", "elements": ELEMENTS},
    },
)
INSTRUCTION = {
    "high_level_instruction": "Put the hat of image 2 on the fox of image 1.",
    "content_change_instructions": [{"type": "object_add", "desc": "Add the hat."}],
    "content_that_stay_the_same": [],
    "style_change_instructions": [],
    "style_that_stay_the_same": [],
}
IDEOGRAM_EDIT = json.dumps(
    {"target_canvas": {"aspect_ratio": "4:3"}, "instruction_caption": INSTRUCTION}
)
SIZE = (64, 32)
RED, BLUE = (Frames(*SIZE, (rgb * 2048,)) for rgb in (b"\xff\0\0", b"\0\0\xff"))


def answer(content):
    """A chat server's whole answer."""
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}


@contextlib.contextmanager
def answering(payload, status=200):
    """A server that answers every request alike, with bytes or JSON: its
    port, and the bodies it was sent."""
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            bodies.append(json.loads(self.rfile.read(length)))
            self.do_GET()

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            yield server.server_port, bodies
        finally:
            server.shutdown()
            worker.join()


class Tokenizer(ImagePadTokenizer):
    """One whose tokens 40 to 42 are the prompts it is to write."""

    def __init__(self):
        super().__init__()
        self.fragments |= {
            40: CAPTION,
            41: "[Shot 1] Waves.\n",
            42: EDITED,
            43: IDEOGRAM_CAPTION,
            44: IDEOGRAM_EDIT,
            45: IDEOGRAM_CAPTION.replace("Snow.", "Snow. " * 500),
            46: IDEOGRAM_CAPTION.replace("3:2", "1:9"),
        }


class RewritingTestCase(HarnessTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.installation = Path(temporary.name)
        self.texts = self.installation / "rewriting"
        self.texts.mkdir()
        for name, text in TEXTS.items():
            (self.texts / name).write_text(text)


def check_server(port):
    rewriting.check_server(port, pictures=False)


def told(content):
    """What a message's parts say, None for a picture."""
    return [part.get("text") for part in content]


class RewritingTest(RewritingTestCase):
    def picture(self, port):
        return rewriting.picture(port, self.texts, PROMPT)

    def edit(self, port, given, size=None):
        return rewriting.edit(port, self.texts, PROMPT, given, size)

    def video(self, port, *, seconds=124 / 24, keyframes=(), given=()):
        return rewriting.video(
            port, self.texts, "waves", SIZE, seconds, keyframes, given
        )

    def refusal(self, port, ask=None):
        with self.assertRaises(ModelError) as refused:
            (ask or self.picture)(port)
        return str(refused.exception)

    def assert_shows(self, part, picture):
        """That part of a message is this picture of one color."""
        data = part["image_url"]["url"].partition("base64,")[2]
        image = Image.open(io.BytesIO(base64.b64decode(data)))
        self.assertEqual(image.size, (picture.width, picture.height))
        for low, high in image.getextrema():
            self.assertLessEqual(high - low, 1)
        for shown, own in zip(image.getpixel((0, 0)), picture.pixels[0]):
            self.assertAlmostEqual(shown, own, delta=1)

    def test_a_picture_sends_the_request_its_expander_is_published_with(self):
        with answering(answer(CAPTION)) as (port, bodies):
            self.assertEqual(self.picture(port), ("A red fox.", "3:2"))
        [body] = bodies
        messages = [
            {"role": "system", "content": "Answer in JSON."},
            {
                "role": "user",
                "content": f'Fill in {{"expanded_caption": ...}}.\nPrompt: {PROMPT}\n',
            },
        ]
        self.assertEqual(
            body,
            PARAMETERS | {"messages": messages, "max_tokens": rewriting.MAX_TOKENS},
        )

    def test_a_video_sends_the_guide_with_its_task_length_size_and_frames(self):
        first, last = (0, RED), (123, BLUE)
        for frames, task, keyframes, labels in (
            (124, "T2VA", [], []),
            (243, "I2VA", [first], ["<Picture 1>, the first frame, at 0.00 seconds:"]),
            (362, "L2VA", [last], ["<Picture 1>, the last frame, at 15.08 seconds:"]),
            (
                124,
                "FL2VA",
                [first, last],
                [
                    "<Picture 1>, the first frame, at 0.00 seconds:",
                    "<Picture 2>, the last frame, at 5.17 seconds:",
                ],
            ),
        ):
            with (
                self.subTest(task=task),
                answering(answer(" [Shot 1] Waves.\n")) as (port, bodies),
            ):
                written = self.video(port, seconds=frames / 24, keyframes=keyframes)
                self.assertEqual(written, "[Shot 1] Waves.")
                [body] = bodies
                system, user = body.pop("messages")
                # Whatever effort the server has for a request that names none.
                self.assertEqual(
                    body,
                    {"reasoning_effort": "xhigh", "max_tokens": rewriting.MAX_TOKENS},
                )
                self.assertTrue(system["content"].endswith("\n\n# The guide\n"))
                stated, *shown = user["content"]
                seconds = {124: "5.17", 243: "10.12", 362: "15.08"}[frames]
                self.assertEqual(
                    stated["text"],
                    f"Task: {task}\nDuration: {seconds} seconds\nSize: 64x32\n"
                    "Request: waves",
                )
                self.assertEqual([part["text"].strip() for part in shown[::2]], labels)
                for part, (_, picture) in zip(shown[1::2], keyframes, strict=True):
                    self.assert_shows(part, picture)

    def test_an_edit_sends_its_pictures_each_after_its_name_and_shape(self):
        given = [
            Reference(Path("hat"), ("<Picture 1>",), ("", RED), RED, size=(3024, 4032)),
            Reference(Path("man"), ("<Picture 2>",), ("", BLUE), RED, size=(500, 500)),
        ]
        for size, shape in ((None, "adaptive"), ((2496, 1664), "3:2")):
            with (
                self.subTest(size=size),
                answering(answer(EDITED)) as (port, bodies),
            ):
                self.assertEqual(self.edit(port, given, size), ("A red hat.", "4:3"))
                [body] = bodies
                [message] = body.pop("messages")
                form = body.pop("response_format")
                self.assertEqual(
                    form["json_schema"]["schema"]["required"], list(json.loads(EDITED))
                )
                published = PARAMETERS | {"max_tokens": rewriting.MAX_TOKENS}
                published.pop("response_format")
                self.assertEqual(body, published)
                self.assertEqual(message["role"], "user")
                self.assertEqual(
                    told(message["content"]),
                    [
                        TEXTS["edit_prompt.txt"],
                        "Reference Image Count:\n"
                        "2 input image(s), labeled <Picture 1> through <Picture 2>.",
                        "Reference Media:\n- <Picture 1> [aspect_ratio 3:4]",
                        None,
                        "Reference Media:\n- <Picture 2> [aspect_ratio 1:1]",
                        None,
                        "\nUser Editing Instruction (JSON string):\n"
                        '"a {red} fox beside a sign, \\"营业中\\""\n\n'
                        f"User Aspect Ratio Selection:\n{shape}\n\n"
                        "Apply the instructions above to the supplied inputs and "
                        "reference images. Output only the required two-field JSON "
                        "object.",
                    ],
                )
                self.assert_shows(message["content"][3], RED)
                self.assert_shows(message["content"][5], BLUE)

    def test_ideograms_caption_has_neither_a_shape_nor_boxes(self):
        elements = [
            {key: each[key] for key in each if key != "bbox"} for each in ELEMENTS
        ]
        written = (
            '{"high_level_description":"A fox beside a sign.",'
            '"compositional_deconstruction":{"background":"Snow.","elements":'
            f"{json.dumps(elements, ensure_ascii=False, separators=(',', ':'))}}}}}"
        )
        for size, asked, ratio in ((None, "auto", "3:2"), ((1024, 1536), "2:3", "2:3")):
            with (
                self.subTest(size=size),
                answering(answer(IDEOGRAM_CAPTION)) as (port, bodies),
            ):
                self.assertEqual(
                    rewriting.caption(port, PROMPT, [], size), (written, ratio)
                )
                [body] = bodies
                system, user = body["messages"]
                self.assertTrue(system["content"].startswith("You convert a natural"))
                self.assertTrue(
                    system["content"].endswith("`on a transparent background`.")
                )
                self.assertEqual(
                    user["content"],
                    f"TARGET IMAGE ASPECT RATIO: {asked} (width:height).\n"
                    f"User idea: {PROMPT}",
                )
                form = body["response_format"]["json_schema"]
                self.assertEqual(
                    form["schema"]["required"], list(json.loads(IDEOGRAM_CAPTION))
                )

    def test_ideograms_edit_is_shown_its_pictures_ahead_of_their_shapes(self):
        given = [
            Reference(Path("fox"), ("image 1",), (), RED, size=(3024, 4032), seen=RED),
            Reference(Path("hat"), ("image 2",), (), RED, size=(500, 500), seen=BLUE),
        ]
        with answering(answer(IDEOGRAM_EDIT)) as (port, bodies):
            prompt, ratio = rewriting.caption(port, PROMPT, given, None)
        self.assertEqual(json.loads(prompt), {"instruction_caption": INSTRUCTION})
        self.assertEqual(ratio, "4:3")
        [system, user] = bodies[0]["messages"]
        self.assertTrue(system["content"].startswith("You are a meticulous"))
        text = (
            "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 3:4\n  image 2: 1:1\n\n"
            f"USER PROMPT:\n{PROMPT}"
        )
        self.assertEqual(told(user["content"]), [None, None, text])
        self.assert_shows(user["content"][0], RED)
        self.assert_shows(user["content"][1], BLUE)

    def test_a_video_is_told_what_its_references_are_and_shown_the_pictures(self):
        clip = Frames(*SIZE, (bytes(6144),) * 56)
        given = [
            Reference(Path("a"), ("<Video 1>", "<Audio 1>"), (), clip, bytes(8)),
            Reference(Path("b"), ("<Picture 1>",), ("<Picture 1>: ", BLUE), BLUE),
            Reference(Path("c"), ("<Audio 2>",), (), Frames(), bytes(8 * 80_000)),
            Reference(Path("d"), ("<Video 2>",), (), clip),
        ]
        with answering(answer("[Shot 1] Waves.")) as (port, bodies):
            self.assertEqual(self.video(port, given=given), "[Shot 1] Waves.")
        [system, user] = bodies[0]["messages"]
        first, second = map(TEXTS.get, ("guide.md", "references.md"))
        self.assertIn(f"\n\n{first}", system["content"])
        self.assertTrue(system["content"].endswith(f"\n\n{second}"))
        stated, *parts = user["content"]
        self.assertTrue(stated["text"].startswith("Task: Ref2VA\nDuration: 5.17"))
        self.assertEqual(
            told(parts),
            [
                "\n<Video 1>, a video of 2.33 seconds, with the sound <Audio 1>\n",
                "\n<Picture 1>:\n",
                None,
                "\n<Audio 2>, a sound of 2.50 seconds\n",
                "\n<Video 2>, a video of 2.33 seconds\n",
            ],
        )
        self.assert_shows(parts[2], BLUE)

    def test_a_splash_server_writes_each_after_its_reasoning(self):
        plans = (Plan([[1], [26], [each]]) for each in (40, 42, 41, 43, 44))
        runtime = FakeRuntime(*plans)
        server = self.harness(runtime, tokenizer=Tokenizer()).server
        port = server.server_port
        given = [Reference(Path("hat"), ("<Picture 1>",), ("", RED), RED, size=SIZE)]
        self.assertEqual(self.picture(port), ("A red fox.", "3:2"))
        self.assertEqual(self.edit(port, given), ("A red hat.", "4:3"))
        self.assertEqual(self.video(port, given=given), "[Shot 1] Waves.")
        self.assertEqual(rewriting.caption(port, PROMPT, [], None)[1], "3:2")
        self.assertEqual(rewriting.caption(port, PROMPT, given, None)[1], "4:3")

    def test_a_refusal_is_told_in_the_servers_words(self):
        harness = self.harness(vision=False, api_key="secret")
        port = harness.server.server_port
        for ask in (check_server, self.picture):
            self.assertIn("set SPLASH_API_KEY", self.refusal(port, ask))
        with mock.patch.dict(os.environ, {"SPLASH_API_KEY": "secret"}):
            said = self.refusal(
                port, lambda port: self.video(port, keyframes=[(0, RED)])
            )
        self.assertIn("this model is serving without vision", said)

    def test_an_answer_that_was_cut_off_is_no_prompt(self):
        runtime = FakeRuntime(
            Plan([[1], [26], [12]], reason="length"), Plan([[1], [26]])
        )
        port = self.harness(runtime, tokenizer=Tokenizer()).server.server_port
        for ask in (self.picture, self.video):
            self.assertIn("stopped before", self.refusal(port, ask))

    def test_what_is_no_splash_server_is_told_as_none(self):
        for status, payload in (
            (404, {"detail": "Not Found"}),
            (404, {"error": "not found"}),
            (500, b""),
            (200, b"<html>"),
            (200, ["ok"]),
            (200, {"choices": []}),
            (200, {"data": []}),
            (200, {"data": [{"id": "a-model", "owned_by": "another"}]}),
            # Of a chat server that takes no schema.
            (200, answer("A red fox.")),
            (200, answer('{"caption": "A red fox."}')),
        ):
            with (
                self.subTest(status=status, payload=payload),
                answering(payload, status) as (port, _),
            ):
                for ask in (check_server, self.picture):
                    self.assertIn(
                        f"no Splash server answers on port {port}",
                        self.refusal(port, ask),
                    )


class CommandTest(RewritingTestCase):
    """`splash generate --rewrite`, whose model is installed."""

    def setUp(self):
        super().setUp()
        keep_stop_signals(self)
        for patch in (
            mock.patch.object(generate.diffusion, "prepare"),
            mock.patch.object(
                generate.assembly,
                "hold",
                return_value=(self.installation, contextlib.nullcontext()),
            ),
            # Started, it would fail.
            mock.patch.object(generate.paths, "BINARY", self.installation / "none"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def rewrite(self, *arguments):
        """main's status, stdout and stderr."""
        with (
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()) as said,
        ):
            status = generate.main(["waves", "--rewrite", *arguments])
        return status, output.getvalue(), said.getvalue()

    def photo(self):
        photo = self.installation / "photo.png"
        Image.new("RGB", (96, 64), "red").save(photo)
        return photo

    def test_the_prompt_is_printed_and_nothing_made(self):
        # Where no output could be written, as nothing is.
        self.installation.chmod(0o555)
        self.addCleanup(self.installation.chmod, 0o755)
        picture = ("--model", "Comfy-Org/MiniMax-H3-Image")
        runtime = FakeRuntime(*(Plan([[1], [26], [token]]) for token in (40, 40, 41)))
        port = self.harness(runtime, tokenizer=Tokenizer()).server.server_port
        with (
            contextlib.chdir(self.installation),
            mock.patch.dict(os.environ, {"SPLASH_PORT": str(port)}),
        ):
            status, output, said = self.rewrite(*picture)
            self.assertEqual((status, output), (0, "A red fox.\n"), said)
            self.assertIn("an image of 3:2, such as --size 2496x1664\n", said)
            for arguments, prompt, ratio in (
                (picture, "A red fox.", "3:2"),
                ((), "[Shot 1] Waves.", None),
            ):
                status, output, said = self.rewrite(*arguments, "--json")
                self.assertEqual(status, 0, said)
                self.assertEqual(
                    json.loads(output),
                    {"event": "rewritten", "prompt": prompt, "ratio": ratio},
                )

    def test_references_are_written_for(self):
        photo = self.photo()
        runtime = FakeRuntime(*(Plan([[1], [26], [token]]) for token in (42, 42, 41)))
        harness = self.harness(runtime, tokenizer=Tokenizer(), max_context=8192)
        port = str(harness.server.server_port)
        picture = ("--model", "Comfy-Org/MiniMax-H3-Image")
        for arguments, prompt, size in (
            # As many pixels as the default size has, or the one given.
            (picture, "A red hat.\n", "2368x1760"),
            ((*picture, "--size", "1024x1024"), "A red hat.\n", "1184x896"),
            ((), "[Shot 1] Waves.\n", None),
        ):
            with self.subTest(arguments=arguments), stand_in_video({}):
                status, output, said = self.rewrite(
                    *arguments, "--reference", str(photo), "--port", port
                )
                self.assertEqual((status, output), (0, prompt), said)
                self.assertIn(f"{photo} is <Picture 1>", said)
                self.assertEqual("an image of 4:3, such as" in said, size is not None)
                self.assertIn(size or "", said)

    def test_an_edit_by_ideogram_is_told_a_size_only_for_another_shape(self):
        tokenizer_files(self.installation / "tokenizer")
        photo = self.installation / "photo.png"
        runtime = FakeRuntime(*(Plan([[1], [26], [44]]) for _ in range(2)))
        harness = self.harness(runtime, tokenizer=Tokenizer(), max_context=32768)
        port = str(harness.server.server_port)
        model = ("--model", IDEOGRAM, "--port", port)
        for size, said_of_it in (
            ((400, 300), "of 4:3, as an edit has without a --size\n"),
            ((400, 400), "of 4:3, such as --size 2368x1760\n"),
        ):
            Image.new("RGB", size, "red").save(photo)
            status, output, said = self.rewrite(*model, "--reference", str(photo))
            self.assertEqual(status, 0, said)
            self.assertEqual(json.loads(output), {"instruction_caption": INSTRUCTION})
            self.assertIn(said_of_it, said)
            self.assertNotIn("warning", said)

    def test_what_ideogram_does_not_take_of_a_caption_is_told(self):
        tokenizer_files(self.installation / "tokenizer")
        runtime = FakeRuntime(*(Plan([[1], [26], [token]]) for token in (45, 46, 45)))
        harness = self.harness(runtime, tokenizer=Tokenizer(), max_context=32768)
        port = str(harness.server.server_port)
        model = ("--model", IDEOGRAM, "--port", port)
        for told_of_it in (
            f"tokens long, and {IDEOGRAM} reads 2,048: shorten it\n",
            "an image of 1:9, to which --size 832x4992 is the nearest\n",
        ):
            status, output, said = self.rewrite(*model)
            self.assertEqual(status, 0, said)
            self.assertIn("compositional_deconstruction", json.loads(output))
            self.assertIn(told_of_it, said)
        _, output, said = self.rewrite(*model, "--json")
        self.assertIn(f"warning: {json.loads(output)['warning']}\n", said)

    def test_pictures_are_told_a_chat_model_that_reads_none(self):
        photo = self.photo()
        port = str(self.harness(vision=False).server.server_port)
        for option in ("--reference", "--first-frame"):
            with self.subTest(option=option), stand_in_video({}):
                status, output, said = self.rewrite(option, str(photo), "--port", port)
                self.assertEqual((status, output), (1, ""))
                self.assertIn("reads no images", said)
        generate.diffusion.prepare.assert_not_called()

    def test_a_missing_server_is_told_before_the_model_is_installed(self):
        with answering(b"") as (port, _):
            pass
        status, output, said = self.rewrite("--port", str(port))
        self.assertEqual((status, output), (1, ""))
        self.assertIn(f"error: no Splash server answers on port {port}", said)
        generate.diffusion.prepare.assert_not_called()

    def test_a_stop_ends_the_chat_models_request(self):
        plan = Plan([[1]], block=True)
        runtime = FakeRuntime(plan)
        port = self.harness(runtime).server.server_port

        def stop():
            plan.started.wait(2)
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

        stopping = threading.Thread(target=stop)
        stopping.start()
        self.addCleanup(stopping.join)
        status, output, said = self.rewrite("--port", str(port))
        self.assertEqual((status, output), (128 + signal.SIGINT, ""), said)
        wait_until(plan.ended.is_set, "the request went on")


if __name__ == "__main__":
    unittest.main()
