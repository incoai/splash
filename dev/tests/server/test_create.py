"""The page that makes images and videos: its server, which runs no language model,
and its script, executed whole over what that server says of the models."""

import http.client
import itertools
import json
import re
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.generation_fixtures import (
    IDEOGRAM,
    PICTURE,
    QWEN,
    REFERENCES,
    VIDEO,
    Z_IMAGE,
    GenerationTestCase,
)
from install import diffusion, generation_models, paths
from server import create, loopback

NODE = shutil.which("node")
PAGE = Path(create.__file__).with_name("create.html")

# The page's script with a minimal DOM and a server that the test answers for.
HARNESS = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(process.argv[1], 'utf8');
const listed = JSON.parse(process.argv[2]);
let focused = null;
const markup = html.slice(html.indexOf('<header'), html.indexOf('<script>'));

class Element {
  constructor(tag = 'div') {
    Object.assign(this, {tagName: tag.toUpperCase(), handlers: {}, style: {}, children: [], attributes: {},
      value: '', textContent: '', hidden: false, classList: {add() {}, remove() {}, toggle() {}}});
  }
  // A menu's own, wherever its options lie.
  get options() { return this.children.flatMap(child => child.tagName === 'OPTGROUP' ? child.children : [child]); }
  addEventListener(name, handler) { this.handlers[name] = handler; }
  append(...children) { children.forEach(child => this.insertBefore(child, null)); }
  replaceChildren(...children) { this.children = []; this.append(...children); }
  insertBefore(child, next) {
    child.remove?.();
    child.parent = this;
    this.children.splice(next ? this.children.indexOf(next) : this.children.length, 0, child);
  }
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this);
    this.parent = null;
  }
  setAttribute(name, value) { this.attributes[name] = value; }
  insertAdjacentHTML() {} pause() {}
  focus() { focused = this; }
}

function open({models = listed, storage = new Map(), tab = new Map(), hash = ''} = {}) {
  const elements = {};
  for (const [, tag, id, rest] of markup.matchAll(/<(\w+)\b[^>]*?\bid="([^"]+)"([^>]*)>/g)) {
    elements[id] = Object.assign(new Element(tag), {hidden: / hidden/.test(rest), parentElement: new Element()});
  }
  const requests = [], handlers = {}, files = [];
  const page = {elements, requests, handlers, files, storage, models, passed: 0};
  const context = vm.createContext({
    document: {
      body: new Element(), getElementById: id => elements[id], createElement: tag => new Element(tag), querySelectorAll: () => [],
      addEventListener(name, handler) { handlers[name] = handler; },
    },
    addEventListener(name, handler) { handlers[name] = handler; },
    sessionStorage: {getItem: key => tab.get(key) ?? null, setItem: (key, value) => tab.set(key, value)},
    localStorage: {getItem: key => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value)},
    URL: {createObjectURL: file => `blob:${files.push(file)}`, revokeObjectURL() {}},
    setTimeout: call => setImmediate(call), setInterval() {}, clearInterval() {},
    Date: class extends Date { static now() { return super.now() + page.passed; } },
    location: {hash}, URLSearchParams,
    AbortController, TextDecoder, Uint8Array, Blob, File, FormData, atob, console,
    fetch(path, options = {}) {
      if (path === 'create/models') {
        return page.models ? Promise.resolve(answer({data: page.models})) : Promise.reject(new TypeError('Load failed'));
      }
      return new Promise((resolve, reject) => {
        requests.push({path, method: options.method ?? 'GET', signal: options.signal, resolve, reject,
          fields: typeof options.body === 'string' ? JSON.parse(options.body) : options.body && Object.fromEntries(options.body)});
        if (options.signal?.aborted) reject(options.signal.reason);
        options.signal?.addEventListener('abort', () => reject(options.signal.reason));
      });
    },
  });
  vm.runInContext(html.match(/<script>([\s\S]*)<\/script>/)[1], context);
  return page;
}

const settle = async () => { for (let turn = 0; turn < 20; turn++) await new Promise(setImmediate); };
const answer = (body, ok = true) => ({ok, statusText: 'Bad Gateway', json: async () => body, blob: async () => new Blob(['a video'])});
const refuse = message => answer({error: {message}}, false);
const pick = (page, id, value) => {
  assert.ok(page.elements[id].options.some(option => option.value === value && !option.disabled), `${id} has no ${value}`);
  page.elements[id].value = value;
  page.elements[id].handlers.change?.();
};
const write = (page, text) => { page.elements.prompt.value = text; page.elements.prompt.handlers.input(); };
const submit = page => page.elements.form.handlers.submit({preventDefault() {}});
const titles = (page, id) => page.elements[id].options.map(option => option.textContent);
const visible = (page, ...ids) => ids.filter(id => !page.elements[id].hidden);
const views = page => visible(page, 'idle', 'question', 'busy', 'failed', 'result');
const add = (page, type = 'image/png') => {
  page.elements.file.files = [new File(['a picture'], 'a.png', {type})];
  page.elements.file.handlers.change();
};
// The body of an answer in events, which the test sends one by one.
function events() {
  const waiting = [], given = [];
  const read = () => new Promise(resolve => given.length ? resolve(given.shift()) : waiting.push(resolve));
  const give = chunk => waiting.length ? waiting.shift()(chunk) : given.push(chunk);
  return {response: {ok: true, body: {getReader: () => ({read})}},
    send(event) { give({value: Buffer.from(`event: any\ndata: ${JSON.stringify(event)}\n\n`), done: false}); },
    raw(text) { give({value: Buffer.from(text), done: false}); },
    end() { give({done: true}); }};
}
async function make(page, seed = 7) {
  const stream = events();
  page.requests.at(-1).resolve(stream.response);
  stream.send({type: 'image_generation.completed', b64_json: 'QUJD', seed, size: '1024x1024', made_in: 12.9});
  await settle();
}
"""


# An installer that says what it was asked for, and downloads while there is a file `hold`.
INSTALLER = """
import json, pathlib, sys, time
root = pathlib.Path(__file__).parent
(root / "asked").write_text(json.dumps(sys.argv[1:]))
print("Installing it: 1.6 GB to download", flush=True)
print("{no event, though it begins as one", flush=True)
behaviour = (root / "behaviour").read_text()
if behaviour == "garbles":
    print(json.dumps({"event": "download"}), flush=True)
    time.sleep(60)
if behaviour == "dies":
    sys.exit(3)
# Of a whole model, most of which is here.
for done in (17_300_000_000, 17_700_000_000):
    print(json.dumps({"event": "download", "repo": "a/b", "done": done, "total": 18_900_000_000}), flush=True)
    time.sleep(0.3)
while (root / "hold").exists():
    time.sleep(0.01)
if behaviour == "refuses":
    print(json.dumps({"event": "error", "kind": "offline", "message": "no connection"}), flush=True)
    sys.exit(1)
print(json.dumps({"event": "prepared", "outcome": "updated"}), flush=True)
"""
# The page where Ideogram's license is accepted.
ACCEPT = "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy"


class DownloadsTestCase(GenerationTestCase):
    """A made-up installer beside the made-up engine, and what models lack."""

    def setUp(self):
        super().setUp()
        (self.root / "installer.py").write_text(INSTALLER)
        installer = (sys.executable, str(self.root / "installer.py"))

        def lacking(selection, steps=None):
            whole = 0 if selection.model in self.installed else 17_300_000_000
            return [whole, 1_600_000_000 if steps in self.lacking else 0]

        def wanting(selection):
            return {
                "bytes": sum(lacking(selection)),
                "room": self.room_for,
                "accept": ACCEPT if selection.model == IDEOGRAM else None,
            }

        for patch in (
            mock.patch.object(create, "INSTALLER", installer),
            mock.patch.object(diffusion, "lacking", lacking),
            mock.patch.object(diffusion, "size", sum),
            mock.patch.object(diffusion, "wanting", wanting),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    room_for = 18_000_000_000


class PageServerTest(DownloadsTestCase):
    """What answers behind the page."""

    def setUp(self):
        super().setUp()
        self.page = create.make_server(0)
        self.addCleanup(self.page.server_close)
        self.page.generation_jobs = self.jobs
        thread = threading.Thread(
            target=self.page.serve_forever, kwargs={"poll_interval": 0.01}
        )
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.page.shutdown)

    def ask(self, method, path, body=None, **headers):
        address = "127.0.0.1", self.page.server_port
        connection = http.client.HTTPConnection(*address, timeout=30)
        self.addCleanup(connection.close)
        body = None if body is None else json.dumps(body)
        headers = {"Content-Type": "application/json", **headers}
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        return response.status, response.headers["Content-Type"], response.read()

    def test_it_serves_the_page_and_the_api_of_images_and_videos_alone(self):
        page = (200, "text/html; charset=utf-8", PAGE.read_bytes())
        self.assertEqual(self.ask("GET", "/"), page)
        self.assertEqual(self.ask("GET", "/favicon.ico")[0], 200)
        listing = json.loads(self.ask("GET", "/v1/models")[2])["data"]
        self.assertEqual({model["id"] for model in listing}, self.installed)
        made = self.ask(
            "POST",
            "/v1/images/generations",
            {"model": QWEN, "prompt": "a", "size": "64x32"},
        )
        self.assertEqual((made[0], json.loads(made[2])["size"]), (200, "64x32"))
        for method, path in (
            ("GET", "/chat-assets/markdown-links.js"),
            ("GET", "/status"),
            ("GET", "/metrics"),
            ("GET", "/ready"),
            ("GET", "/v1/responses/resp_1"),
            ("POST", "/v1/chat/completions"),
            ("POST", "/v1/messages"),
            ("POST", "/tokenize"),
            ("POST", "/v1/memory/release"),
        ):
            with self.subTest(path=path):
                body = {} if method == "POST" else None
                self.assertEqual(self.ask(method, path, body)[0], 404)

    def test_a_server_of_a_language_model_has_none_of_it(self):
        """Nor does anything that is asked of one download."""
        origin = {"Origin": f"http://127.0.0.1:{self.server.server.server_port}"}
        for method, path, body in (
            ("GET", "/create/models", None),
            ("POST", "/create/fetch", {"model": QWEN}),
        ):
            answer = self.server.request(method, path, body, headers=origin)
            self.assertEqual(answer[0], 404)

    def fetch(self, body, **headers):
        """What the page's own path answers, its events read where it streams."""
        origin = {"Origin": f"http://127.0.0.1:{self.page.server_port}"}
        status, kind, said = self.ask(
            "POST", "/create/fetch", body, **{**origin, **headers}
        )
        if kind != "text/event-stream":
            return status, json.loads(said)["error"]["message"]
        lines = said.decode().splitlines()
        return status, [json.loads(x[6:]) for x in lines if x.startswith("data: ")]

    def test_it_lists_what_can_be_downloaded_after_what_is_here(self):
        self.installed, self.lacking = {QWEN, f"{Z_IMAGE}:BF16"}, (4,)
        listing = json.loads(self.ask("GET", "/create/models")[2])["data"]
        here = [model["id"] for model in listing if model["installed"]]
        self.assertEqual(here, [QWEN, f"{Z_IMAGE}:BF16"])
        # In int8 alone, and of no model that is here in other weights.
        others = [model["id"] for model in listing if not model["installed"]]
        self.assertEqual(others, [VIDEO, REFERENCES, PICTURE, IDEOGRAM])
        offers = {model["id"]: model for model in listing}
        self.assertEqual(
            [each["bytes"] for each in offers[QWEN]["generation"]["steps"]],
            [0, 1_600_000_000],
        )
        self.assertEqual(
            offers[IDEOGRAM]["download"],
            {"bytes": 17_300_000_000, "room": self.room_for, "accept": ACCEPT},
        )
        # The API says of these no more than before.
        listing = json.loads(self.ask("GET", "/v1/models")[2])["data"]
        self.assertEqual({model["id"] for model in listing}, self.installed)
        self.assertNotIn("bytes", json.dumps(listing))

    def test_the_installer_says_what_a_model_takes(self):
        """Its own answer, in place of the made-up one, for a Mac without any."""
        mock.patch.stopall()
        root = self.root / "none"
        answer = mock.Mock()
        with (
            mock.patch.object(create.paths, "MODELS", root / "models"),
            mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(root / "hub")),
        ):
            create.get_models(answer)
        offers = answer.send_json.call_args.args[1]["data"]
        self.assertEqual(
            {
                offer["id"]: round(offer["download"]["bytes"] / 1e9, 1)
                for offer in offers
            },
            {
                VIDEO: 58.4,
                REFERENCES: 55.5,
                PICTURE: 49.3,
                QWEN: 17.3,
                Z_IMAGE: 14.6,
                IDEOGRAM: 19.3,
            },
        )
        pages = [offer["download"]["accept"] for offer in offers]
        self.assertEqual(pages, [None] * 5 + [ACCEPT])
        self.assertGreater(offers[0]["download"]["room"], 0)

    def test_a_download_tells_its_progress_and_why_it_failed(self):
        self.lacking = (4,)
        status, events = self.fetch({"model": QWEN, "steps": 4})
        self.assertEqual((status, events[-1]), (200, {"type": "fetch.completed"}))
        # Of what its user was asked for, and not of what was here before.
        self.assertEqual(
            {key: events[-2][key] for key in ("progress", "done", "total")},
            {"progress": 25, "done": 400_000_000, "total": 1_600_000_000},
        )
        self.assertEqual({e["type"] for e in events[:-1]}, {"fetch.progress"})
        self.assertEqual({e["stage"] for e in events[:-1]}, {"fetch"})
        asked = json.loads((self.root / "asked").read_text())
        self.assertEqual(asked, [QWEN, "prepare", "--json-progress", "--steps=4"])
        self.fetch({"model": PICTURE})
        asked = json.loads((self.root / "asked").read_text())
        self.assertEqual(asked, [PICTURE, "prepare", "--json-progress"])
        (self.root / "behaviour").write_text("refuses")
        _, events = self.fetch({"model": QWEN})
        failed = events[-1]["error"]
        self.assertEqual(
            (failed["message"], failed["code"]), ("no connection", "offline")
        )

    def test_a_download_ends_whatever_its_installer_says(self):
        started = []
        popen = subprocess.Popen

        def start(*arguments, **options):
            started.append(popen(*arguments, **options))
            return started[-1]

        for behaviour in ("dies", "garbles"):
            with (
                self.subTest(behaviour),
                mock.patch.object(create.subprocess, "Popen", start),
                mock.patch.object(create, "log_unexpected") as unexpected,
            ):
                (self.root / "behaviour").write_text(behaviour)
                _, events = self.fetch({"model": Z_IMAGE})
                failed = events[-1]["error"]
                self.assertEqual(failed["message"], "the download ended unexpectedly")
                self.assertEqual(failed["code"], "download_failed")
                self.assertEqual(unexpected.called, behaviour == "garbles")
                # Nor does it outlive that.
                self.assertIsNotNone(started[-1].wait(10))

    def test_only_its_own_page_downloads_and_only_what_there_is(self):
        for body, headers, status in (
            ({"model": QWEN}, {"Origin": ""}, 403),
            ({"model": QWEN}, {"Origin": "https://example.com"}, 403),
            ({"model": QWEN}, {"Content-Type": "text/plain"}, 415),
            ({"model": "someone/else"}, {}, 400),
            ({"model": QWEN, "steps": 5}, {}, 400),
            ({"model": QWEN, "to": "/tmp"}, {}, 400),
            ({}, {}, 400),
        ):
            with self.subTest(body=body, headers=headers):
                self.assertEqual(self.fetch(body, **headers)[0], status)
        self.assertFalse((self.root / "asked").exists())
        # The API goes on without, whoever asks.
        self.installed = {QWEN}
        status = self.ask(
            "POST", "/v1/images/generations", {"model": PICTURE, "prompt": "a"}
        )[0]
        self.assertEqual((status, (self.root / "asked").exists()), (404, False))

    def test_a_download_ends_with_its_page_or_its_server(self):
        fetches = self.page.app.fetches
        for leave in (
            lambda connection: connection.close(),
            lambda _: create.stop(self.page),
        ):
            self.hold()
            address = "127.0.0.1", self.page.server_port
            connection = http.client.HTTPConnection(*address, timeout=30)
            self.addCleanup(connection.close)
            origin = f"http://127.0.0.1:{self.page.server_port}"
            headers = {"Content-Type": "application/json", "Origin": origin}
            body = json.dumps({"model": Z_IMAGE})
            connection.request("POST", "/create/fetch", body, headers)
            self.until(lambda: any(fetch.total for fetch in fetches))
            [fetch] = fetches
            leave(connection)
            self.assertEqual(fetch.process.wait(30), -15)
            self.until(lambda: not fetches)


@unittest.skipUnless(NODE, "Node.js is required to execute the page's tests")
class PageTest(DownloadsTestCase):
    installed = {VIDEO, REFERENCES, PICTURE, QWEN, Z_IMAGE, IDEOGRAM}
    lacking = (4,)

    def run_page(self, program):
        """Run it over the models that its server would list."""
        answer = mock.Mock()
        create.get_models(answer)
        listing = answer.send_json.call_args.args[1]["data"]
        result = subprocess.run(
            [NODE, "-e", f"{HARNESS}(async () => {{{program}}})();", PAGE]
            + [json.dumps(listing)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_it_asks_no_other_host(self):
        self.assertNotRegex(PAGE.read_text(), r"https?://")

    def test_its_colors_are_the_chat_pages(self):
        def themes(page):
            """What the light theme sets and what the dark one does."""
            light, dark, *_ = re.findall(r":root \{(.*?)\}", page.read_text(), re.S)
            return [set(re.findall(r"--.+;", theme)) for theme in (light, dark)]

        chat = PAGE.with_name("chat.html")
        for own, chats in zip(themes(PAGE), themes(chat), strict=True):
            self.assertTrue(own)
            self.assertLessEqual(own, chats)

    def test_it_words_a_failed_download_as_the_app_and_comfyui_do(self):
        table = re.search(r"const TROUBLES = \{(.*?)\};", PAGE.read_text(), re.S)[1]
        sentences = re.findall(r"'(.+)'", table)
        self.assertEqual(len(sentences), 3)
        for other in (
            "app/Sources/Splash/Installer.swift",
            "comfyui/comfyui-splash/web/downloads.js",
        ):
            words = (paths.ROOT / other).read_text()
            for sentence in sentences:
                with self.subTest(other=other, sentence=sentence):
                    self.assertIn(f'"{sentence}"', words)

    def test_it_opens_on_the_model_that_it_was_opened_with(self):
        asked, unknown = (
            loopback.page_url(8100, model).partition("/")[2].partition("/")[2]
            for model in ("Comfy-Org/Qwen-Image-2.1:Turbo", "none/such")
        )
        self.run_page(
            f"const asked = {json.dumps('#' + asked.partition('#')[2])};"
            f" const unknown = {json.dumps('#' + unknown.partition('#')[2])};"
            + r"""
for (const [hash, model] of [[asked, 'Comfy-Org/Qwen-Image-2.1:Turbo'], [unknown, 'Comfy-Org/Z-Image-Turbo'], ['', 'Comfy-Org/Z-Image-Turbo']]) {
  const page = open({hash});
  await settle();
  assert.equal(page.elements.model.value, model);
}
"""
        )

    def test_the_menus_have_what_the_picked_model_takes(self):
        self.run_page(r"""
const page = open();
await settle();
assert.deepEqual(views(page), ['idle']);
assert.deepEqual(page.elements.model.children.map(group => [group.label, group.children.map(option => option.textContent)]), [
  ['Images', ['MiniMax-H3-Image', 'Qwen-Image-2.1', 'Z-Image-Turbo', 'Ideogram-4.6']],
  ['Videos', ['MiniMax-H3', 'MiniMax-H3 from pictures']]]);
// The quickest comes first, with what it makes unless asked for another size.
assert.equal(page.elements.model.value, 'Comfy-Org/Z-Image-Turbo');
assert.equal(page.elements.model.title, 'Comfy-Org/Z-Image-Turbo');
assert.deepEqual([page.elements.steps, page.elements.shape, page.elements.size].map(menu => menu.value), ['8', '1:1', '1 MP']);
assert.equal(page.elements.seconds.parentElement.hidden, true);
assert.equal(page.elements.attach.title, 'Add a picture to edit, with Qwen-Image-2.1');
assert.equal(page.elements.license.hidden, true);

pick(page, 'model', 'Comfy-Org/Qwen-Image-2.1:Turbo');
assert.deepEqual(titles(page, 'steps'), ['8 steps', '4 steps · 1.6 GB to download']);
// The smaller size first, whatever the model's own is, as the larger one takes minutes.
assert.equal(page.elements.size.value, '1 MP');
assert.deepEqual(titles(page, 'size'), ['1 MP', '4 MP · slower']);
assert.equal(page.elements.attach.title, 'Add a picture to edit');
assert.match(page.elements.notice.textContent, /^It is licensed for research and evaluation alone, .* from Qwen\.$/);
assert.match(page.elements.terms.href, /Qwen-Image-2\.1-Turbo\/blob\/main\/LICENSE$/);
assert.equal(page.elements.license.hidden, false);

// Of one whose file alone says its steps there is no choice of them.
pick(page, 'model', 'Comfy-Org/MiniMax-H3-Image');
assert.equal(page.elements.steps.parentElement.hidden, true);

pick(page, 'shape', '9:16');
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
assert.deepEqual(titles(page, 'steps'), ['6 steps', '8 steps', '4 steps · 1.6 GB to download', '2 steps']);
assert.deepEqual([page.elements.shape, page.elements.size, page.elements.seconds].map(menu => menu.value), ['9:16', '480p', '3']);
""")

    def test_every_size_it_offers_is_one_the_model_makes(self):
        said = self.run_page(r"""
const page = open();
await settle();
write(page, 'a cat');
const sizes = [];
for (const {id} of listed.filter(model => !model.generation.picture?.required)) {
  pick(page, 'model', id);
  for (const shape of titles(page, 'shape')) for (const {value: size} of page.elements.size.options) {
    pick(page, 'shape', shape);
    pick(page, 'size', size);
    submit(page);
    sizes.push([id, shape, size, page.requests.at(-1).fields.size]);
    page.requests.at(-1).resolve(refuse('enough'));
    await settle();
  }
}
console.log(JSON.stringify(sizes));
""")
        sizes = json.loads(said)
        self.assertEqual(len(sizes), 5 * 5 * 2)
        for (name, size), offered in itertools.groupby(sizes, lambda s: (s[0], s[2])):
            for _, shape, _, asked in offered:
                with self.subTest(model=name, shape=shape, size=size, asked=asked):
                    across, down = map(int, asked.split("x"))
                    self.assertTrue(generation_models.named(name).makes((across, down)))
                    self.assertEqual((across % 32, down % 32), (0, 0))
                    wide, high = map(int, shape.split(":"))
                    self.assertAlmostEqual(across * high / down / wide, 1, delta=0.05)

    def test_the_weights_are_named_where_a_model_has_both(self):
        self.installed = {QWEN, f"{QWEN}-BF16", f"{Z_IMAGE}:BF16"}
        self.run_page(r"""
const page = open();
await settle();
assert.deepEqual(titles(page, 'model').slice(0, 4), ['Qwen-Image-2.1 (INT8)', 'Qwen-Image-2.1 (BF16)', 'Z-Image-Turbo', 'MiniMax-H3 · 17.3 GB']);
assert.equal(page.elements.model.value, 'Comfy-Org/Z-Image-Turbo:BF16');
""")

    def test_an_image_is_made_shown_and_made_again(self):
        self.run_page(r"""
const page = open();
const {elements} = page;
await settle();
assert.equal(elements.generate.disabled, true);
write(page, '  a red fox  ');
assert.equal(elements.generate.disabled, false);
elements.prompt.handlers.keydown({key: 'Enter', shiftKey: true, preventDefault() { assert.fail(); }});
elements.prompt.handlers.keydown({key: 'Enter', keyCode: 229, preventDefault() { assert.fail(); }});
elements.prompt.handlers.keydown({key: 'Enter', preventDefault() {}});
const [{path, method, fields}] = page.requests;
assert.deepEqual([method, path], ['POST', 'v1/images/generations']);
assert.deepEqual(fields, {model: 'Comfy-Org/Z-Image-Turbo', prompt: 'a red fox', steps: '8', size: '1024x1024', stream: 'true'});
assert.deepEqual(views(page), ['busy']);
assert.equal(elements.generate.textContent, 'Stop');

const stream = events();
page.requests[0].resolve(stream.response);
for (const [state, words, passed] of [
  [{status: 'queued'}, 'Starting', 0],
  [{status: 'queued'}, 'Waiting for another one to be made', 2000],
  [{status: 'in_progress', stage: 'text'}, 'Reading the prompt'],
  [{status: 'in_progress', stage: 'denoise', step: 3, steps: 8, progress: 21}, 'Step 3 of 8'],
  [{status: 'in_progress', stage: 'denoise', step: null, progress: 30}, 'Making it'],
  [{status: 'in_progress', stage: 'decode', progress: 90}, 'Decoding'],
]) {
  page.passed = passed ?? page.passed;
  stream.send({type: 'image_generation.progress', ...state});
  await settle();
  assert.equal(elements.doing.textContent, words);
  assert.equal(elements.said.textContent, words);
  assert.equal(elements.progress.value, state.progress ?? 0);
}
// The picture may come in pieces.
const text = `event: x\ndata: ${JSON.stringify({type: 'image_generation.completed', b64_json: 'QUJD', seed: 7, size: '1024x1024', made_in: 7.64})}\n\n`;
stream.raw(text.slice(0, 30));
stream.raw(text.slice(30));
await settle();
assert.deepEqual(views(page), ['result']);
assert.equal(await page.files[0].text(), 'ABC');
assert.equal(elements.image.src, 'blob:1');
assert.match(elements.about.textContent, /^1024 × 1024 · 8 steps · made in 7\.6 s · seed 7$/);
assert.equal(elements.said.textContent, 'The image is ready');
assert.equal(elements.download.href, 'blob:1');
assert.match(elements.download.download, /^splash-\d{8}-\d{6}\.png$/);
assert.equal(elements.strip.children.length, 0);

// Again as it was made, though the form asks for something else now.
write(page, 'a blue whale');
elements.again.handlers.click();
assert.deepEqual(page.requests[1].fields, fields);
await make(page, 8);
assert.match(elements.about.textContent, /seed 8$/);
assert.deepEqual(elements.strip.children.map(button => button.attributes['aria-current']), ['true', 'false']);
const buttons = [...elements.strip.children];
buttons[1].handlers.click();
assert.match(elements.about.textContent, /seed 7$/);
// Each button stays the one it is, which may be pressed or have the keyboard meanwhile.
elements.again.handlers.click();
await settle();
assert.deepEqual(elements.strip.children.map(button => buttons.indexOf(button)), [-1, 0, 1]);
assert.equal(elements.strip.children[0].children[0].className, 'waiting');
const [begun] = elements.strip.children;
await make(page, 9);
assert.equal(elements.strip.children[0], begun);
assert.equal(begun.children[0].tagName, 'IMG');
assert.deepEqual(elements.strip.children.map(button => button.attributes['aria-current']), ['true', 'false', 'false']);
""")

    def test_the_model_used_last_is_the_first_one_the_next_time(self):
        self.run_page(r"""
const page = open();
await settle();
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
write(page, 'waves');
submit(page);
const next = open({storage: page.storage});
await settle();
assert.equal(next.elements.model.value, 'Comfy-Org/MiniMax-H3');
assert.equal(next.elements.prompt.value, '');
// A page that is loaded again has its prompt still.
const tab = new Map();
const before = open({tab});
await settle();
write(before, 'written with care');
const after = open({tab});
await settle();
assert.equal(after.elements.prompt.value, 'written with care');
assert.equal(after.elements.generate.disabled, false);
// A browser that keeps nothing has the quickest, and makes as well.
const none = {get() { throw new Error('denied'); }, set() { throw new Error('denied'); }};
const other = open({storage: none, tab: none});
await settle();
assert.equal(other.elements.model.value, 'Comfy-Org/Z-Image-Turbo');
write(other, 'a cat');
submit(other);
assert.equal(other.requests.length, 1);
""")

    def test_a_stop_leaves_what_was_there(self):
        self.run_page(r"""
const page = open();
await settle();
write(page, 'a cat');
submit(page);
await make(page);
submit(page);
assert.deepEqual(views(page), ['busy']);
submit(page);
await settle();
assert.deepEqual(views(page), ['result']);
assert.equal(page.elements.generate.textContent, 'Generate');
assert.equal(page.elements.strip.children.length, 0);

assert.equal(page.elements.said.textContent, 'Stopped');

// So with a video, whose request ends too as the page is left, which may come back.
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
for (const stop of [() => submit(page), () => page.handlers.pagehide()]) {
  submit(page);
  assert.deepEqual(views(page), ['busy']);
  stop();
  assert.equal(page.requests.at(-1).signal.aborted, true);
  await settle();
  assert.deepEqual(views(page), ['result']);
}
""")

    def test_a_video_is_a_job_that_leaves_the_server(self):
        self.run_page(r"""
const page = open();
await settle();
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
pick(page, 'steps', '2');
pick(page, 'seconds', '3');
write(page, 'waves');
submit(page);
assert.deepEqual(page.requests[0].fields, {model: 'Comfy-Org/MiniMax-H3', prompt: 'waves', steps: '2', size: '832x480', seconds: '3', stream: 'true'});
const stream = events();
page.requests[0].resolve(stream.response);
stream.send({type: 'video.progress', id: 'video_1', status: 'in_progress', stage: 'denoise', step: 2, steps: 2});
await settle();
assert.equal(page.elements.doing.textContent, 'Step 2 of 2');
stream.send({type: 'video.completed', id: 'video_1', status: 'completed', error: null, seed: 5, size: '832x480', made_in: 128.2});
await settle();
assert.equal(page.requests[1].path, 'v1/videos/video_1/content');
page.requests[1].resolve(answer());
await settle();
assert.deepEqual([page.requests[2].method, page.requests[2].path], ['DELETE', 'v1/videos/video_1']);
assert.equal(page.elements.said.textContent, 'The video is ready');
assert.deepEqual(visible(page, 'result', 'video', 'image'), ['result', 'video']);
assert.match(page.elements.about.textContent, /^832 × 480 · 3 s long · 2 steps · made in 2 min 8 s · seed 5$/);
assert.match(page.elements.download.download, /\.mp4$/);
""")

    def test_a_picture_is_edited_begun_from_or_referred_to(self):
        self.run_page(r"""
const page = open();
await settle();
write(page, 'a cat');
add(page, 'text/plain');
assert.equal(page.elements.picture.hidden, true);
// This model takes none, and one that does is picked for it.
assert.equal(page.elements.model.value, 'Comfy-Org/Z-Image-Turbo');
add(page);
assert.equal(page.elements.model.value, 'Comfy-Org/Qwen-Image-2.1:Turbo');
Object.assign(page.elements.preview, {naturalWidth: 3024, naturalHeight: 4032});
page.elements.preview.handlers.load();
assert.equal(page.elements.picture.hidden, false);
assert.equal(titles(page, 'shape')[0], 'As the picture');
assert.equal(page.elements.size.parentElement.hidden, true);
submit(page);
let {path, fields} = page.requests.at(-1);
assert.equal(path, 'v1/images/edits');
assert.equal(fields.image.name, 'a.png');
assert.ok(!('size' in fields));
await make(page);
pick(page, 'shape', '1:1');
pick(page, 'size', '1 MP');
submit(page);
assert.equal(page.requests.at(-1).fields.size, '1024x1024');
await make(page);

// A video starts from it, in the nearest shape unless one is picked.
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
assert.equal(page.elements.shape.value, '1:1');
pick(page, 'model', 'Comfy-Org/Qwen-Image-2.1:Turbo');
pick(page, 'shape', '');
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
assert.equal(page.elements.shape.value, '3:4');
submit(page);
({path, fields} = page.requests.at(-1));
assert.deepEqual([path, fields.first_frame.name, fields.size], ['v1/videos', 'a.png', '544x736']);
page.requests.at(-1).resolve(refuse('no'));
await settle();

pick(page, 'model', 'Comfy-Org/MiniMax-H3:Ref2VA');
submit(page);
assert.equal(page.requests.at(-1).fields.reference.name, 'a.png');
page.requests.at(-1).resolve(refuse('no'));
await settle();
page.elements.remove.handlers.click();
assert.equal(page.elements.generate.disabled, true);

// Picking a model that takes no picture takes it off.
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
add(page);
pick(page, 'model', 'Comfy-Org/Z-Image-Turbo');
assert.equal(page.elements.picture.hidden, true);
""")

    def test_a_picture_is_pasted_and_dropped_and_text_stays_text(self):
        self.run_page(r"""
const page = open();
await settle();
pick(page, 'model', 'Comfy-Org/Qwen-Image-2.1:Turbo');
const files = [new File(['a picture'], 'a.png', {type: 'image/png'})];
const handled = (handler, data) => {
  let prevented = false;
  handler({clipboardData: data, dataTransfer: data, preventDefault() { prevented = true; }});
  return prevented;
};
const {picture, prompt, remove} = page.elements;
for (const [handler, data, prevented, shown] of [
  [prompt.handlers.paste, {files, getData: () => ''}, true, true],
  [prompt.handlers.paste, {files, getData: () => 'a cat'}, false, true],
  [prompt.handlers.paste, {files: [], getData: () => 'a cat'}, false, false],
  [page.handlers.dragover, {types: ['text/plain'], files: []}, false, false],
  [page.handlers.drop, {types: ['text/plain'], files: []}, false, false],
  [page.handlers.dragover, {types: ['Files'], files: []}, true, false],
  [page.handlers.drop, {types: ['Files'], files}, true, true],
]) {
  assert.deepEqual([handled(handler, data), !picture.hidden], [prevented, shown]);
  remove.handlers.click();
}
// An image that was made is dragged from its place, whatever a browser has for that.
page.elements.remove.handlers.click();
write(page, 'a cat');
submit(page);
await make(page);
page.elements.image.handlers.dragstart();
assert.equal(handled(page.handlers.dragover, {types: ['text/html'], files: []}), true);
assert.equal(handled(page.handlers.drop, {types: ['text/html'], files: []}), true);
page.elements.image.handlers.dragend();
assert.equal(picture.hidden, false);
submit(page);
assert.equal(await page.requests.at(-1).fields.image.text(), 'ABC');
await make(page);
assert.equal(handled(page.handlers.dragover, {types: ['text/html'], files: []}), false);
handled(page.handlers.drop, {types: ['Files'], files: [new File(['a'], 'cake.pdf', {type: 'application/pdf'})]});
assert.deepEqual(views(page), ['failed']);
assert.equal(page.elements.failed.textContent, 'There is no picture in cake.pdf');
""")

    def test_a_hurry_does_no_harm(self):
        self.run_page(r"""
const page = open();
await settle();
const prevented = (handler, event) => {
  let done = false;
  handler({...event, preventDefault() { done = true; }});
  return done;
};
// A double click on Generate does not stop what its first one began.
const {click} = page.elements.generate.handlers;
assert.deepEqual([prevented(click, {detail: 1}), prevented(click, {detail: 2})], [false, true]);
// The browser asks before it leaves a page that makes something, and that alone.
assert.equal(prevented(page.handlers.beforeunload, {}), false);
write(page, 'a cat');
submit(page);
assert.equal(prevented(page.handlers.beforeunload, {}), true);
await make(page);
assert.equal(prevented(page.handlers.beforeunload, {}), false);
""")

    def test_what_goes_wrong_is_said_in_the_apis_words(self):
        self.run_page(r"""
const page = open();
await settle();
write(page, 'a cat');
const failed = async act => {
  submit(page);
  act(page.requests.at(-1));
  await settle();
  assert.deepEqual(views(page), ['failed']);
  assert.equal(page.elements.generate.textContent, 'Generate');
  return page.elements.failed.textContent;
};
const inEvents = give => ({resolve}) => { const stream = events(); resolve(stream.response); give(stream); };
assert.equal(await failed(({resolve}) => resolve(refuse('the prompt is empty'))), 'The prompt is empty');
assert.equal(await failed(({resolve}) => resolve({ok: false, statusText: 'Bad Gateway', json: async () => { throw new Error(); }})), 'Bad Gateway');
assert.equal(await failed(inEvents(stream => stream.send({error: {message: 'not enough memory'}}))), 'Not enough memory');
assert.equal(await failed(inEvents(stream => stream.end())), 'The server ended before this was done');
assert.match(await failed(({resolve}) => resolve({ok: false, status: 413, json: async () => ({})})), /^The picture is too large\./);
assert.equal(await failed(({reject}) => reject(new TypeError('Load failed'))), 'Splash does not answer. Start it again with splash create');
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
assert.equal(await failed(inEvents(stream => stream.send({error: {message: 'the engine stopped'}}))), 'The engine stopped');
// The next one takes its place, and can be seen again after another failure.
pick(page, 'model', 'Comfy-Org/Z-Image-Turbo');
submit(page);
await make(page);
assert.deepEqual(views(page), ['result']);
assert.equal(page.elements.strip.children.length, 0);
await failed(({resolve}) => resolve(refuse('no')));
page.elements.strip.children[0].handlers.click();
assert.deepEqual(views(page), ['result']);
// It stays as the server ends, which a page that opens then says.
page.models = null;
page.handlers.visibilitychange();
await settle();
assert.deepEqual(views(page), ['result']);
const late = open({models: null});
await settle();
assert.deepEqual(views(late), ['failed']);
assert.equal(late.elements.failed.textContent, 'Splash does not answer. Start it again with splash create');
""")

    def test_what_is_missing_is_downloaded_after_one_question(self):
        self.installed = {QWEN}
        self.run_page(r"""
const page = open();
const {elements} = page;
await settle();
assert.equal(elements.model.value, 'Comfy-Org/Qwen-Image-2.1:Turbo');
assert.deepEqual(elements.model.children.map(group => [group.label, group.children.map(option => option.textContent)]), [
  ['Images', ['Qwen-Image-2.1']],
  ['To download', ['MiniMax-H3 · 17.3 GB', 'MiniMax-H3 from pictures · 17.3 GB', 'MiniMax-H3-Image · 17.3 GB', 'Z-Image-Turbo · 17.3 GB', 'Ideogram-4.6 · 17.3 GB']]]);
assert.deepEqual(titles(page, 'steps'), ['8 steps', '4 steps · 1.6 GB to download']);

write(page, 'a cat');
pick(page, 'steps', '4');
submit(page);
assert.deepEqual(views(page), ['question']);
assert.equal(focused, elements.question);
assert.equal(elements['question-title'].textContent, 'Download 1.6 GB first?');
assert.equal(elements['question-text'].textContent, 'Qwen-Image-2.1 needs more files to make it in 4 steps.');
assert.deepEqual(visible(page, 'gated', 'room'), []);
// Nothing is fetched without the click, nor once something else is asked for.
elements['not-now'].handlers.click();
assert.deepEqual(views(page), ['idle']);
submit(page);
elements.form.handlers.input();
assert.deepEqual(views(page), ['idle']);
assert.equal(page.requests.length, 0);

submit(page);
elements['fetch-now'].handlers.click();
assert.equal(page.requests[0].path, 'create/fetch');
assert.deepEqual(page.requests[0].fields, {model: 'Comfy-Org/Qwen-Image-2.1:Turbo', steps: 4});
const stream = events();
page.requests[0].resolve(stream.response);
stream.send({type: 'fetch.progress', stage: 'fetch', progress: 0, done: 0, total: 0});
await settle();
assert.equal(elements.doing.textContent, 'Preparing the model');
stream.send({type: 'fetch.progress', stage: 'fetch', progress: 25, done: 400000000, total: 1600000000});
await settle();
assert.deepEqual(views(page), ['busy']);
assert.deepEqual([elements.doing.textContent, elements.elapsed.textContent, elements.progress.value], ['Downloading', '400 MB of 1.6 GB', 25]);
// With the time that is left, or that nothing comes.
page.passed = 60000;
stream.send({type: 'fetch.progress', stage: 'fetch', progress: 50, done: 800000000, total: 1600000000});
await settle();
assert.match(elements.elapsed.textContent, /^800 MB of 1\.6 GB · about [12] min left$/);
page.passed = 130000;
stream.send({type: 'fetch.progress', stage: 'fetch', progress: 50, done: 800000000, total: 1600000000});
await settle();
assert.equal(elements.elapsed.textContent, '800 MB of 1.6 GB · no progress for 1 min 10 s');
// It goes on by itself, and need not ask again.
page.models = listed.map(model => JSON.parse(JSON.stringify(model).replace('1600000000', '0')));
stream.send({type: 'fetch.completed'});
await settle();
assert.equal(page.requests[1].path, 'v1/images/generations');
assert.equal(page.requests[1].fields.steps, '4');
await make(page);
assert.deepEqual(views(page), ['result']);
assert.deepEqual(titles(page, 'steps'), ['8 steps', '4 steps']);
assert.equal(elements.steps.value, '4');

// A stop ends the download with its request, and nothing is made.
pick(page, 'model', 'Comfy-Org/Z-Image-Turbo');
assert.equal(elements.license.hidden, false);
assert.deepEqual(titles(page, 'steps'), ['8 steps']);
submit(page);
elements['fetch-now'].handlers.click();
submit(page);
await settle();
assert.deepEqual(views(page), ['result']);
assert.equal(page.requests.length, 3);

// Of files that another program has downloaded there is nothing to ask.
page.models = listed.map(model => ({...model, download: {...model.download, bytes: 0},
  generation: {...model.generation, steps: model.generation.steps.map(each => ({...each, bytes: 0}))}}));
page.handlers.visibilitychange();
await settle();
assert.ok(titles(page, 'model').includes('Z-Image-Turbo'));
submit(page);
assert.deepEqual(views(page), ['busy']);
assert.equal(page.requests.at(-1).path, 'create/fetch');
""")

    def test_the_question_goes_with_what_it_was_asked_for(self):
        """Whatever changes the form or the view takes its place."""
        self.installed = {QWEN}
        self.run_page(r"""
const page = open();
const {elements} = page;
await settle();
write(page, 'make it blue');
submit(page);
await make(page);
const ask = () => {
  pick(page, 'model', 'Comfy-Org/Z-Image-Turbo');
  submit(page);
  assert.deepEqual(views(page), ['question']);
};
// A picture picks a model that takes it, and is made from that.
ask();
add(page);
assert.deepEqual(views(page), ['result']);
submit(page);
const {path, fields} = page.requests.at(-1);
assert.deepEqual([path, fields.model, fields.image.name], ['v1/images/edits', 'Comfy-Org/Qwen-Image-2.1:Turbo', 'a.png']);
await make(page);
// So does taking one off.
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
add(page);
submit(page);
assert.deepEqual(views(page), ['question']);
elements.remove.handlers.click();
assert.deepEqual(views(page), ['result']);
// What is looked at in its place stays as the page is come back to.
ask();
elements.strip.children[0].handlers.click();
page.handlers.visibilitychange();
await settle();
assert.deepEqual(views(page), ['result']);
// A model that is no longer offered, as the other weights of it are here now, asks nothing.
ask();
page.models = listed.filter(model => !model.id.includes('Z-Image'));
page.handlers.visibilitychange();
await settle();
assert.deepEqual(views(page), ['result']);
page.models = listed;
page.handlers.visibilitychange();
await settle();
// What goes wrong is said at once.
ask();
page.handlers.drop({dataTransfer: {types: ['Files'], files: [new File(['a'], 'cake.pdf', {type: 'application/pdf'})]}, preventDefault() {}});
assert.deepEqual(views(page), ['failed']);
""")

    def test_a_refusal_waits_for_who_comes_back_from_the_license(self):
        self.installed = {QWEN}
        self.run_page(r"""
const page = open();
const {elements} = page;
await settle();
write(page, 'a cat');
pick(page, 'model', 'ideogram-ai/Ideogram-4.6-dev-Comfy');
submit(page);
elements['fetch-now'].handlers.click();
pick(page, 'model', 'Comfy-Org/Qwen-Image-2.1:Turbo');
const stream = events();
page.requests.at(-1).resolve(stream.response);
stream.send({error: {code: 'gated', message: 'its license has to be accepted first'}});
await settle();
page.handlers.visibilitychange();
await settle();
assert.deepEqual(views(page), ['question']);
assert.equal(elements['question-title'].textContent, 'Download 17.3 GB first?');
assert.match(elements['question-text'].textContent, /^Ideogram-4\.6,/);
""")

    def test_a_download_that_broke_off_asks_for_the_rest(self):
        self.installed = set()
        self.run_page(r"""
const page = open();
const {elements} = page;
await settle();
write(page, 'a cat');
const left = JSON.parse(JSON.stringify(listed).replaceAll('17300000000', '1300000000'));
for (const [code, words] of [['offline', 'Splash couldn’t reach Hugging Face.'], ['interrupted', 'The connection to Hugging Face dropped'], ['disk', 'The disk is full.']]) {
  submit(page);
  elements['fetch-now'].handlers.click();
  const stream = events();
  page.requests.at(-1).resolve(stream.response);
  page.models = left;
  stream.send({error: {code, message: '[Errno 54] Connection reset by peer'}});
  await settle();
  assert.deepEqual(views(page), ['failed']);
  assert.ok(elements.failed.textContent.startsWith(words) && elements.failed.textContent.endsWith(', then try again.'));
  assert.ok(titles(page, 'model').includes('Z-Image-Turbo · 1.3 GB'));
}
submit(page);
assert.equal(elements['question-title'].textContent, 'Download 1.3 GB first?');
// So after a stop.
elements['fetch-now'].handlers.click();
page.models = listed;
submit(page);
await settle();
assert.ok(titles(page, 'model').includes('Z-Image-Turbo · 17.3 GB'));
""")

    def test_it_opens_on_a_model_that_needs_no_download_if_there_is_one(self):
        self.installed = set()
        self.run_page(r"""
const files = listed.map(model => !model.id.includes('Qwen') ? model : {...model, download: {...model.download, bytes: 0},
  generation: {...model.generation, steps: model.generation.steps.map(each => ({...each, bytes: each.bytes - model.download.bytes}))}});
for (const [models, first] of [[listed, 'Comfy-Org/Z-Image-Turbo'], [files, 'Comfy-Org/Qwen-Image-2.1:Turbo']]) {
  const page = open({models});
  await settle();
  assert.equal(page.elements.model.value, first);
  // Which lacks what other steps need alone.
  if (models === listed) continue;
  assert.deepEqual(titles(page, 'steps'), ['8 steps', '4 steps · 1.6 GB to download']);
  write(page, 'a cat');
  pick(page, 'steps', '4');
  submit(page);
  assert.equal(page.elements['question-text'].textContent, 'Qwen-Image-2.1 needs more files to make it in 4 steps.');
}
""")

    def test_a_gated_model_and_a_full_disk_say_what_to_do(self):
        self.installed, self.room_for = set(), 17_000_000_000
        self.run_page(r"""
const page = open();
const {elements} = page;
await settle();
// Without any model it opens on the quickest, which a click would download.
assert.deepEqual(views(page), ['idle']);
assert.equal(elements.model.value, 'Comfy-Org/Z-Image-Turbo');
write(page, 'a cat');
pick(page, 'model', 'ideogram-ai/Ideogram-4.6-dev-Comfy');
submit(page);
assert.deepEqual(visible(page, 'gated', 'room'), ['gated', 'room']);
assert.equal(elements['question-text'].textContent, 'Ideogram-4.6, the model that makes it, is not on this Mac yet.');
assert.equal(elements['gated-page'].href, 'https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy');
assert.equal(elements.room.textContent, 'The disk has room for 17.0 GB only. Make room for the rest first.');
assert.equal(elements['fetch-now'].disabled, true);
// Who has made room comes back to a question that knows of it.
page.models = listed.map(model => ({...model, download: {...model.download, room: 99e9}}));
page.handlers.visibilitychange();
await settle();
assert.deepEqual([views(page), visible(page, 'room')], [['question'], []]);
assert.equal(elements['fetch-now'].disabled, false);

// Refused, it asks again and says what is to be done, for what was asked for.
assert.equal(elements.refused.hidden, true);
for (const _ of [1, 2]) {
  elements['fetch-now'].handlers.click();
  const stream = events();
  page.requests.at(-1).resolve(stream.response);
  stream.send({error: {code: 'gated', message: 'its license has to be accepted first: open ...'}});
  await settle();
  assert.deepEqual(views(page), ['question']);
  assert.deepEqual(visible(page, 'gated', 'refused', 'room'), ['gated', 'refused']);
  assert.equal(page.requests.at(-1).fields.model, 'ideogram-ai/Ideogram-4.6-dev-Comfy');
}
""")

    def test_a_model_that_is_picked_as_the_models_are_read_stays_picked(self):
        self.run_page(r"""
const page = open();
await settle();
page.handlers.visibilitychange();
pick(page, 'model', 'Comfy-Org/MiniMax-H3');
await settle();
assert.equal(page.elements.model.value, 'Comfy-Org/MiniMax-H3');
assert.equal(page.elements.model.title, 'Comfy-Org/MiniMax-H3');
""")


if __name__ == "__main__":
    unittest.main()
