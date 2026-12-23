"""What the plugin adds to ComfyUI's page, in node: the question for a download and its card
(web/downloads.js), and what the nodes say (notice.js), in Chinese too (words.js)."""

import ast
import inspect
import json
import re
import shutil
import subprocess
import unittest

from install import comfyui, generation_models, hub

# ComfyUI's page, as far as downloads.js knows it. It prints what the page did: the
# requests to the plugin, the questions, the notices and what is on the card.
PAGE = """
import { readFileSync } from "node:fs";
const did = (kind, what) => console.log(JSON.stringify([kind, what]));
class Element {
  children = [];
  attributes = {};
  writes = 0;
  get textContent() { return this.text; }
  set textContent(text) { this.text = text; this.writes += 1; }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.children = children; }
  setAttribute(name, value) { this.attributes[name] = value; }
  contains(other) { return this === other || this.children.some((child) => child.contains(other)); }
  focus() { document.activeElement = this; }
  get lastElementChild() { return this.children.at(-1); }
  get shown() { return this.hidden ? [] : [this, ...this.children.flatMap((child) => child.shown)]; }
}
const { launcher, answers, yes, now } = JSON.parse(process.argv[2]);
const events = new EventTarget(), tab = { path: "one.json" }, timers = new Map();
const combo = (value, values) => ({ type: "combo", value, options: { values } });
const listed = ["here.safetensors"];
const loader = combo("mine/lacks.safetensors", listed);
const old = combo("old.safetensors", listed); // whose name comes from outside
const kept = new Map([["now", now], ["ok", launcher]]), stored = new Map();
globalThis.document = { createElement: (tag) => Object.assign(new Element(), { tag }), body: new Element(), head: new Element() };
globalThis.sessionStorage = {
  getItem: (name) => stored.get(name) ?? null,
  setItem: (name, text) => stored.set(name, text),
};
let clock = 0;
globalThis.setTimeout = (does, after) => (timers.set(++clock, { does, after }), clock);
globalThis.clearTimeout = (which) => timers.delete(which);
const pass = async (time) => {
  for (const [key, { does, after }] of [...timers]) if (after <= time) timers.delete(key), does();
  await settle();
};
globalThis.local = (text) => text;
globalThis.api = {
  addEventListener: (name, does) => events.addEventListener(name, does),
  fetchApi: async (route, { method = "GET", body } = {}) => {
    if (method === "GET") {
      const ok = kept.get("ok");
      return { ok, json: async () => ok ? kept.get("now") : JSON.parse("404: Not Found") };
    }
    did(method, [route, body && JSON.parse(body)]);
    return { ok: true, json: async () => answers.shift() ?? null };
  },
};
let extension;
globalThis.app = {
  registerExtension: (one) => (extension = one),
  rootGraph: {
    nodes: [
      { mode: 0, title: "Load Diffusion Model", widgets: [loader, combo("here.safetensors", () => listed), combo("euler", ["euler"])] },
      { mode: 0, widgets: [combo("here.safetensors", { "here.safetensors": 1 }), combo(undefined, undefined)] },
      { mode: 2, widgets: [combo("muted.safetensors", [])] },
      { mode: 4, widgets: [combo("passed by.safetensors", [])] },
      { mode: 0, widgets: [], subgraph: { nodes: [
        { mode: 0, widgets: [combo("inside.safetensors", listed)] },
        { mode: 0, widgets: [old], inputs: ["other", "name"], getSlotFromWidget: (widget) => widget === old && "name", isInputConnected: (slot) => slot === 1 },
      ] } },
    ],
  },
  refreshComboInNodes: async () => did("lists", listed.push("lacks.safetensors", "inside.safetensors")),
  refreshMissingModels: async (how) => did("missing", [loader.value, how]),
  extensionManager: {
    workflow: { activeWorkflow: tab },
    toast: { add: ({ detail }) => did("notice", detail) },
    dialog: { confirm: async (question) => (did("question", question), yes.shift() ?? null) },
  },
};
const settle = async () => { for (let turn = 0; turn < 20; turn++) await null; };
const opened = async () => { extension.afterLoadGraph(); await pass(1000); };
const source = readFileSync(process.argv[1], "utf8").replace(/^import .*$/gm, "");
await import("data:text/javascript," + encodeURIComponent(source));
await settle();
const [box] = document.body.children;
const card = () => did("card", box.shown.map(({ textContent }) => textContent).filter(Boolean));
const button = (name) => box.shown.find(({ textContent, tag }) => tag === "button" && textContent === name);
const press = async (name) => { button(name).onclick(); await settle(); };
const tells = async (news) => {
  const detail = { names: '{"missing":[]}', title: "Z", left: [], done: 0, total: 0, ...news };
  events.dispatchEvent(new CustomEvent("splash.download", { detail }));
  await settle();
  card();
};
"""
TERMS = {
    "title": "Z",
    "bytes": 14_592_710_386,
    "room": 40e9,
    "licenses": [
        {
            "title": "Z",
            "notice": "Its license, Apache 2.0, allows commercial use",
            "url": "https://license",
        }
    ],
    "accept": [],
    "left": [],
}
LACKS = {
    "missing": ["inside.safetensors", "lacks.safetensors"],
    "here": ["here.safetensors"],
}
WANTING = ["POST", ["/splash/download/wanting", LACKS]]
FETCH = ["POST", ["/splash/download", LACKS]]


def page(does, *, answers=(), yes=(), launcher=True, now=None):
    """What ComfyUI's page did, of a program that has it do something. now: what the
    plugin says of a download as the page starts."""
    given = {"answers": [*answers], "yes": [*yes], "launcher": launcher, "now": now}
    script = f"{comfyui.PLUGIN}/web/downloads.js"
    return [json.loads(line) for line in node(PAGE + does, script, json.dumps(given))]


def node(program, *arguments):
    ran = subprocess.run(
        ["node", "--input-type=module", "-e", program, "--", *arguments],
        capture_output=True,
        text=True,
    )
    if ran.returncode:
        raise AssertionError(ran.stderr)
    return ran.stdout.splitlines()


# What the nodes say that the plugin's code has in parts, as it comes to the page.
WHY = "a node of KJNodes changes the queries, keys and values of its attention"
WHOLE = (
    "Splash computes: step 2 of 8, 1.32 s a step",
    "Splash computed 1 step, 12.0 s a step",
    "Splash computed 8 steps, 1.26 s a step. Splash Options has 8-bit weights, which are faster",
    "Splash decoded in 0.52 s",
    "Splash encoded in 0.23 s",
    "This changes nothing: Splash does not compute this model",
    f"ComfyUI computes Z-Image itself, more slowly: {WHY}. Without that node Splash computes it",
    "ComfyUI computes Z-Image itself, more slowly: weight_dtype is fp8_e4m3fn. Set it to default, and "
    "Splash computes it",
    "ComfyUI computes this: device is default",
    "Splash cannot compute this: a node has it make tiling pictures. Without that node Splash computes it. "
    "ComfyUI cannot compute with weights of this GGUF's type. Take a file in Q4_K or the like",
    "ComfyUI computes Z-Image itself, more slowly: this file's weights are int8 without its rotation. "
    "Take the int8 one: its name ends in int8_convrot.safetensors",
    "ComfyUI computes the ControlNet of Z-Image itself, more slowly: its weights are int8 without its "
    "rotation. Take one in 16 bits or int8_convrot",
    "ComfyUI computes VAE itself, more slowly: there is no Splash here that can. Install the Splash app "
    "or update it, and start ComfyUI again. Tried: /1: it is too old, and has no command `steps`; /2: it "
    "does not know the command `steps`; /3: Splash 2.0 speaks version 1 of the protocol and the plugin "
    "version 2: update Splash",
    "ComfyUI computes VAE itself, more slowly: Splash 2.0 speaks version 3 of the protocol and the plugin "
    "version 2: update the plugin",
    "ComfyUI computes VAE itself, more slowly: Splash's engine ended with status -9.\n1\n2",
)
# The code's other texts: parts of these, what the log or ComfyUI's window for errors alone has.
ELSEWHERE = {
    " of 7",
    "7 a step",
    "7 is 7, not 7",
    "7 step7",
    "ComfyUI cannot compute with weights of this GGUF's type. Take a file in Q4_K or the like",
    "MiniMax H3 PDD heads need the sampler's sigma schedule",
    "MiniMax H3 supports batch size 1",
    "Splash 7d in 7",
    "Splash 7 speaks version 7 of the protocol and the plugin version 7: update 7",
    "Splash Options has 8-bit weights, which are faster",
    "Splash cannot compute this: 7. 7",
    "Splash computed 7, 77",
    "Splash's engine ended with status 7.",
    "a node7 7. Without that node Splash computes it",
    "another pack",
    "int8 without its rotation",
    "it is too old, and has no command `steps`7",
    "its name ends in int8_convrot.safetensors",
    "loaded partially",
    "nothing is written in GGUF's formats here",
    "the plugin",
    "there is no Splash here that can. Install the Splash app or update it, and start ComfyUI again. ",
}


def sentences():
    """The texts of the plugin's code that a page may show, with a 7 for what is filled in: not what
    is logged alone, nor the names of nodes and inputs, which nodeDefs.json has, nor what a command
    of Splash's answers."""
    found = set()
    for file in comfyui.PLUGIN.glob("*.py"):
        if file.stem in ("__init__", "nodes", "prompt", "downloads"):
            continue
        tree = ast.parse(file.read_text())
        passed = set()
        for each in ast.walk(tree):
            told = isinstance(each, ast.Expr) and isinstance(each.value, ast.Constant)
            called = getattr(getattr(each, "func", None), "value", None)
            if told or getattr(called, "id", None) == "logging":
                passed |= set(ast.walk(each))
            if isinstance(each, ast.JoinedStr):
                passed |= set(ast.walk(each)) - {each}
        for each in set(ast.walk(tree)) - passed:
            if isinstance(each, ast.JoinedStr):
                parts = (getattr(part, "value", 7) for part in each.values)
                text = "".join(p if isinstance(p, str) else "7" for p in parts)
            elif isinstance(each, ast.Constant) and isinstance(each.value, str):
                text = each.value
            else:
                continue
            if re.search(r"[a-z]{2,} |.\b [a-z]{2}", text):
                found.add(text)
    return found


# What stays as it is in every language.
KEPT = (
    r"https://\S+|1\.pt|z_int8_convrot\.safetensors|hf auth login|Hugging Face|ComfyUI|KJNodes"
    r"|MiniMax(-H3)?|Qwen|Z-Image|Flux|VAE|Splash( App)?|Server|Apache|Mac|GB|\b[YZ]\b"
    r"|fp8(_e4m3fn)?|int8(_convrot)?|weight_dtype|device|default|Ideogram|GGUF|LoRA|ControlNet"
    r"|refiner|e5m2|Q4_K|llama\.cpp|llama-gguf-split --merge|(lacks_\w+)?\.?safetensors|`[^`]*`"
    r"|Load Diffusion Model"
)
SAME = (
    "This Mac has lacks_int8_convrot.safetensors, the same model in other weights. Choose it in “Load "
    "Diffusion Model” in place of lacks_nvfp4_awq.safetensors."
)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class PageTests(unittest.TestCase):
    def in_chinese(self, said, *new, by="splashWords"):
        """What the page says for each of these by one of its tables, by language, of which nothing
        may be English but names, and what is new to it; and the patterns that none of these needs."""
        program = """
            const source = "data:text/javascript," + encodeURIComponent(process.argv[1]);
            const { translated } = await import(source);
            const [said, { menuLabels, ...tables }] = process.argv.slice(2, 4).map((text) => JSON.parse(text));
            const idle = new Set();
            const words = tables[process.argv[4]].map(([pattern, said]) => {
              idle.add(pattern);
              return [pattern, { replace: (...by) => (idle.delete(pattern), said.replace(...by)) }];
            });
            for (const text of said) console.log(JSON.stringify(menuLabels[text] ?? translated(text, words)));
            console.log(JSON.stringify([...idle]));
        """
        words, told = (comfyui.PLUGIN / "web/words.js").read_text(), {}
        self.idle = {}
        for language in ("zh", "zh-TW"):
            table = (comfyui.PLUGIN / f"locales/{language}/main.json").read_text()
            lines = node(program, words, json.dumps(said), table, by)
            *told[language], self.idle[language] = map(json.loads, lines)
            for text, chinese in zip(said, told[language], strict=True):
                with self.subTest(language=language, text=text):
                    left = re.sub("|".join([*new, KEPT]), "", chinese)
                    self.assertNotRegex(left, "[A-Za-z]")
        return told

    def cards(self, does, **more):
        return [texts for kind, texts in page(does, **more) if kind == "card"]

    def test_without_splashs_launcher_the_page_is_as_it_was(self):
        self.assertEqual(page("did('is', extension);", launcher=False), [["is", None]])

    def test_it_asks_once_for_a_workflow_and_downloads_after_a_yes_alone(self):
        """By the names that a run would have: not of a node that is muted or passed by,
        nor one that a link replaces."""
        does = "await opened(); await opened(); await extension.commands[0].function();"
        wanting, question, *again = page(does, answers=[TERMS] * 2, yes=[None, True])
        self.assertEqual((wanting, question[0]), (WANTING, "question"))
        message = question[1]["message"]
        self.assertIn("files of Z that are not on this Mac", message)
        self.assertIn("14.6 GB, and 40.0 GB are free", message)
        self.assertNotIn("does not have", message)
        self.assertIn("allows commercial use.\nhttps://license", question[1]["hint"])
        # The second opening asked nothing. The menu's command asks again.
        self.assertEqual(again, [wanting, question, FETCH])
        [[_, menu]] = page("did('menu', extension.menuCommands);")
        self.assertEqual(menu, [{"path": ["Splash"], "commands": ["Splash.Download"]}])

    def test_what_stands_in_the_way_is_said_before(self):
        accept = [{"title": "Z", "page": "https://page"}]
        more = {"room": 9e9, "accept": accept, "left": ["a.pt", "b.pt"]}
        _, [_, question] = page("await opened();", answers=[TERMS | more])
        self.assertEqual(question["type"], "info")  # with no way to say yes
        self.assertIn("Not enough room", question["title"])
        self.assertIn("5.6 GB more than is free", question["message"])
        self.assertIn("“Download Missing Models with Splash”", question["message"])
        self.assertIn("Splash does not have a.pt, b.pt.", question["message"])
        self.assertIn("https://page", question["hint"])
        self.assertNotIn("the small window that comes next", question["hint"])

    def test_of_several_models_each_license_names_its_own(self):
        free, other = TERMS["licenses"][0], {"title": "Y", "url": "https://other"}
        other["notice"] = "It is licensed for research"
        accept = [{"title": "Y", "page": "https://page"}]
        more = {"title": "Y, Z", "licenses": [other, free], "accept": accept}
        _, [_, question] = page("await opened();", answers=[TERMS | more])
        first, second, gated, later = question["hint"].split("\n\n")
        self.assertEqual(first, "Y: It is licensed for research.\nhttps://other")
        self.assertTrue(second.startswith("Z: Its license, Apache 2.0"))
        self.assertIn("gives the files of Y only to those", gated)
        self.assertIn("the small window that comes next can open that page", later)

    def test_it_asks_about_the_workflow_that_lies_in_front(self):
        does = """
            const asked = opened();
            tab.path = "two.json";
            await asked;
            await opened();
        """
        did = page(does, answers=[TERMS] * 2)
        self.assertEqual([kind for kind, _ in did], ["POST", "POST", "question"])

    def test_a_file_of_the_same_model_in_other_weights_is_named(self):
        does = """
            listed.push("own/lacks_int8_convrot.safetensors", "lacks_more_bf16.safetensors");
            loader.value = "mine/lacks_nvfp4_awq.safetensors";
            await opened();
            await extension.commands[0].function();
        """
        _, [_, question], _, notice = page(does, answers=[TERMS, None])
        self.assertEqual(question["message"].splitlines()[-1], SAME)
        self.assertIn("They take 14.6 GB", question["message"])
        self.assertEqual(notice, ["notice", SAME])

    def test_the_page_and_the_log_know_a_file_in_other_weights_by_one_rule(self):
        log = (comfyui.PLUGIN / "words.py").read_text()
        [rule] = re.findall(r'^_ROUNDED = re\.compile\(r"(.+)\(\?=', log, re.M)
        self.assertIn(f"({rule})?", (comfyui.PLUGIN / "web/downloads.js").read_text())

    def test_where_what_is_here_would_do_for_all_it_asks_only_when_told_to(self):
        does = """
            listed.push("lacks_int8_convrot.safetensors", "inside_bf16.safetensors");
            await opened();
            await opened();
            await extension.commands[0].function();
        """
        notice, wanting, question = page(does, answers=[TERMS])
        self.assertEqual((notice[0], wanting), ("notice", WANTING))
        first, second = notice[1].splitlines()
        self.assertIn("has lacks_int8_convrot.safetensors", first)
        self.assertIn("in place of inside.safetensors", second)
        self.assertIn(notice[1], question[1]["message"])

    def test_what_is_there_already_is_listed_without_a_question(self):
        did = page("await opened();", answers=[TERMS | {"bytes": 0}])
        self.assertEqual(did[:2], [WANTING, ["lists", 3]])
        # Of a file that the user's workflow has in a folder of its own.
        renewed = ["missing", ["lacks.safetensors", {"reloadDefs": False}]]
        self.assertEqual(did[2:], [renewed])

    def test_a_file_of_that_name_in_another_folder_is_taken(self):
        does = 'listed.push("own/lacks.safetensors", "own/inside.safetensors"); await opened();'
        missing = ["missing", ["own/lacks.safetensors", {"reloadDefs": False}]]
        self.assertEqual(page(does), [missing])

    def test_where_there_is_no_question_only_the_command_says_why(self):
        for answer, said in (
            (None, "nothing for Splash to download"),
            ({"failure": {"kind": "disk"}}, "The disk is full"),
            ({"failure": {"message": "it broke"}}, "ComfyUI’s log"),
        ):
            does = "await opened(); await extension.commands[0].function();"
            did = page(does, answers=[answer] * 2)
            self.assertEqual([kind for kind, _ in did], ["POST", "POST", "notice"])
            self.assertIn(said, did[-1][1])

    def test_the_card_follows_the_download_and_its_buttons_do_what_they_say(self):
        does = """
            await tells({ state: "running", title: "" });
            await tells({ state: "running", done: 3.2e9, total: 17.3e9 });
            const stop = button("Stop");
            stop.focus();
            await tells({ state: "running", done: 3.3e9, total: 17.3e9 });
            did("same", stop === button("Stop") && document.activeElement === stop);
            await press("Stop");
            await tells({ state: "stopped" });
            did("focus", document.activeElement === button("Go On"));
            await press("Go On");
            await press("Close");
            card();
            await tells({ state: "failed", failure: { kind: "gated", page: "https://page" } });
            did("page", box.shown.find(({ tag }) => tag === "a").href);
            await press("Try Again");
            await tells({ state: "ready" });
        """
        did = page(does)
        cards = [texts for kind, texts in did if kind == "card"]
        self.assertEqual(cards[0], ["Asking Hugging Face", "▾", "Stop"])
        self.assertEqual(cards[1], ["Downloading Z", "▾", "3.2 GB of 17.3 GB", "Stop"])
        self.assertEqual(cards[3][-2:], ["Close", "Go On"])
        self.assertEqual(cards[4], [])
        self.assertIn("First accept its license", cards[5][2])
        self.assertEqual(cards[5][3:], ["Open Model Page", "Close", "Try Again"])
        self.assertEqual(cards[6], ["Ready", "▾", "Z can be used now.", "Close"])
        said = [each for each in did if each[0] in ("same", "focus", "page")]
        self.assertEqual(
            said, [["same", True], ["focus", True], ["page", "https://page"]]
        )
        asked = ["POST", ["/splash/download", {"missing": []}]]
        self.assertEqual(
            [each for each in did if each[0] in ("DELETE", "POST")],
            [["DELETE", ["/splash/download", None]], asked, asked],
        )
        self.assertIn(["lists", 3], did)

    def test_the_card_says_what_the_workflow_still_needs(self):
        [texts] = self.cards("await tells({ state: 'ready', left: ['a.pt'] });")
        self.assertEqual(texts[0], "Z is on this Mac")
        self.assertIn("asked for it also needs a.pt, which Splash does", texts[2])

    def test_the_card_can_be_folded_and_opens_for_news(self):
        does = """
            await tells({ state: "running" });
            await press("▾");
            await tells({ state: "running", done: 1 });
            await tells({ state: "ready" });
        """
        cards = self.cards(does)
        self.assertEqual(cards[1], ["Downloading Z", "▴"])
        self.assertIn("Close", cards[2])

    def test_the_card_says_when_nothing_comes(self):
        does = """
            await tells({ state: "running", done: 1e9, total: 2e9 });
            await pass(60000);
            card();
            await tells({ state: "running", done: 1.1e9, total: 2e9 });
            await tells({ state: "stopped" });
            await pass(60000);
            card();
        """
        cards = self.cards(does)
        self.assertIn("Nothing has come for a minute", cards[1][2])
        self.assertEqual(cards[2][2], "1.1 GB of 2.0 GB")
        self.assertEqual(cards[4], cards[3])

    def test_a_page_opened_anew_shows_a_download_that_runs_and_no_other(self):
        state = {"names": "{}", "title": "Z", "left": [], "done": 1e9, "total": 2e9}
        [running] = self.cards("card();", now=state | {"state": "running"})
        self.assertIn("1.0 GB of 2.0 GB", running)
        for ended in ("ready", "stopped"):
            self.assertEqual(self.cards("card();", now=state | {"state": ended}), [[]])

    def test_a_comfyui_that_has_started_again_takes_the_card_away(self):
        """Whether Splash opened it again or not."""
        state = {"names": "{}", "title": "Z", "left": [], "done": 1e9, "total": 2e9}
        for since in ('kept.set("now", null)', 'kept.set("ok", false)'):
            does = f"""
                {since};
                events.dispatchEvent(new Event("reconnected"));
                await settle();
                card();
                await extension.commands[0].function();
            """
            did = page(does, now=state | {"state": "running"}, answers=[TERMS])
            self.assertEqual([kind for kind, _ in did], ["card", "POST", "question"])
            self.assertEqual(did[0][1], [])

    def test_what_ended_while_the_page_heard_nothing(self):
        """The loaders have the files then; an end from before the page is told already."""
        state = {"names": "{}", "title": "Z", "left": [], "done": 2e9, "total": 2e9}
        ready = json.dumps(state | {"state": "ready"})
        does = f"""
            kept.set("now", {ready});
            events.dispatchEvent(new Event("reconnected"));
            await settle();
            card();
        """
        did = page(does, now=state | {"state": "running"})
        self.assertEqual([kind for kind, _ in did], ["lists", "missing", "card"])
        self.assertEqual(did[-1][1][0], "Ready")
        self.assertEqual(page(does), [["card", []]])

    def test_a_screen_reader_hears_how_it_ends(self):
        does = """
            await tells({ state: "running" });
            await tells({ state: "running", done: 1 }); // and hears it once
            const [heading] = box.shown.filter(({ role }) => role === "status");
            const [bar] = box.shown.filter(({ tag }) => tag === "progress");
            did("said", [box.ariaLabel, heading.textContent, heading.writes, bar.attributes["aria-labelledby"] === heading.id]);
        """
        self.assertEqual(page(does)[-1][1], ["Splash", "Downloading Z", 1, True])

    def test_all_of_it_is_there_in_chinese(self):
        said = {"Download Missing Models with Splash", "Show More", "Show Less"}
        families = {
            model.family.name: model.family for model in generation_models.MODELS
        }
        for family in families.values():
            terms = {"notice": family.notice, "url": "https://license"}
            terms = [{"title": title, **terms} for title in "YZ"]
            for room in (40e9, 9e9):
                about = {"room": room, "licenses": terms, "left": ["1.pt"]}
                about |= {"accept": [{"title": "Z", "page": "https://page"}]}
                _, [_, question] = page("await opened();", answers=[TERMS | about])
                texts = question["title"], question["message"], question["hint"]
                said |= {line for text in texts for line in text.splitlines() if line}
        # Every kind that the installer tells apart, and a disk that fills amid a file.
        source = inspect.getsource(hub.failure_kind)
        kinds = {*re.findall(r'return "(\w+)"', source), None}
        self.assertLess({"disk", "interrupted", "gated"}, kinds)
        failures = [
            {"kind": kind, "message": "cannot"} for kind in sorted(map(str, kinds))
        ]
        failures.append({"kind": "disk", "needed": 2e9, "available": 1e9})
        failures[0]["page"] = "https://page"  # and a button for it
        cards = [{"state": "failed", "failure": failure} for failure in failures]
        cards += [
            {"state": "failed", "title": "", "failure": {}},
            {"state": "running", "title": ""},
            {"state": "running", "done": 1e9, "total": 2e9},
            {"state": "stopped"},
            {"state": "ready"},
            {"state": "ready", "left": ["1.pt"]},
        ]
        does = "".join(f"await tells({json.dumps(card)});" for card in cards)
        does += "await tells({ state: 'running' }); await pass(60000); card();"
        shown = self.cards(does)
        reasons = [texts[2] for texts in shown[: len(failures)]]
        self.assertEqual(len(set(reasons)), len(failures))
        for text in reasons:
            self.assertNotRegex(text, "NaN|undefined|cannot")
        said |= {text for texts in shown for text in texts}
        script = (comfyui.PLUGIN / "web/downloads.js").read_text()
        notices = re.findall(r'again && tell\((?:others.+? )?"(.+?)"\)', script)
        self.assertEqual(len(notices), 3)
        # And what the nodes say. A new sentence needs its Chinese, and a pattern a sentence.
        code = sentences()
        self.assertLess(ELSEWHERE, code)
        said |= {*notices, *WHOLE, *(code - ELSEWHERE), SAME, "."}
        self.in_chinese(sorted(said))
        self.assertEqual(self.idle, {"zh": [], "zh-TW": []})

    def test_some_of_it_word_by_word(self):
        parts = "step 2 of 8", "weight_dtype", "Tried", "status"
        said = [next(text for text in WHOLE if part in text) for part in parts]
        said.append("something new")
        told = self.in_chinese(said, "something new")["zh"]
        self.assertEqual(told[0], "Splash 正在计算：第 2/8 步，每步 1.32 秒")
        # An option by the name that ComfyUI's page has for it.
        self.assertTrue(
            told[1].endswith(
                "“数据类型”设为 fp8_e4m3fn。改回 default，就由 Splash 计算"
            )
        )
        self.assertIn("试过：/1：版本太旧，没有 `steps` 命令；/2：不支持", told[2])
        self.assertTrue(told[3].endswith("状态码 -9。\n1\n2"))
        self.assertEqual(told[4], "something new")

    def test_splashs_workflows_are_listed_the_simplest_first(self):
        shipped = comfyui.presets()
        listed = {"comfyui-splash": shipped, "another": ["b", "a"]}
        [order] = workflows(
            "console.log(JSON.stringify(await api.getWorkflowTemplates()));", listed
        )
        order = json.loads(order)
        self.assertEqual(order["another"], ["b", "a"])
        self.assertCountEqual(order["comfyui-splash"], shipped)
        script = (comfyui.PLUGIN / "web/workflows.js").read_text()
        self.assertEqual(
            order["comfyui-splash"], re.findall(r'^  "(.+)",$', script, re.M)
        )

    def test_the_notes_and_titles_of_splashs_workflows_are_in_the_pages_language(self):
        files = [json.loads(path.read_text()) for path in SHIPPED]
        self.assertTrue(files)
        said = {
            line
            for file in files
            for block in (file, *file["definitions"]["subgraphs"])
            for each in block["nodes"]
            for text in (each.get("title"), *each["widgets_values"])
            if each["type"] == "MarkdownNote" or text == each.get("title")
            for line in (text or "").split("\n")
            if line and not line.startswith("- `")  # a file, and where it is from
        }
        names = r"`[^`]+`|Splash|\*\*[\w.-]+\*\*|\*[\w.]+( [\d.]+ \w+)?\*|LoRA|M5 Pro|\(https://.+\)"
        self.in_chinese(sorted(said), names, by="splashNotes")
        self.assertEqual(self.idle, {"zh": [], "zh-TW": []})
        # What a user has written into a copy.
        own = [
            "CFG is 1 because the model is distilled.",
            "The seed is on this Mac",
            "a node that I like",
            "video: 5 s",
            "Ready",
            "Stop",
        ]
        self.assertEqual(
            self.in_chinese(own, "[A-Za-z]", by="splashNotes"),
            {"zh": own, "zh-TW": own},
        )
        # As a workflow opens: each line by itself, and nothing in a workflow of another's.
        does = """
            for (const extra of [{ splash: true }, {}]) {
              const note = { type: "MarkdownNote", widgets_values: ["one\\n\\n- two"] };
              const text = { type: "CLIPTextEncode", title: "three", widgets_values: ["four"] };
              const within = { type: "VAEDecode", title: "five", widgets_values: [] };
              const definitions = { subgraphs: [{ nodes: [within] }] };
              await extension.beforeConfigureGraph({ extra, nodes: [note, text], definitions });
              await extension.beforeConfigureGraph({ extra: {}, nodes: [] }); // as one without a block
              console.log(JSON.stringify([note.widgets_values, text, within.title]));
            }
        """
        ours, others = map(json.loads, workflows(does))
        text = {"type": "CLIPTextEncode", "title": "three", "widgets_values": ["four"]}
        self.assertEqual(
            ours, [["<one>\n<>\n<- two>"], text | {"title": "<three>"}, "<five>"]
        )
        self.assertEqual(others, [["one\n\n- two"], text, "five"])

    def test_the_script_of_the_nodes_for_comfyuis_page_is_one(self):
        for script in comfyui.PLUGIN.glob("web/*.js"):
            checked = subprocess.run(
                ["node", "--input-type=module", "--check"],
                input=script.read_text(),
                capture_output=True,
                text=True,
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_the_page_says_of_a_node_what_its_last_run_said(self):
        """Of runs one after another, as ComfyUI's page hears of them: what stands under the
        nodes once each is over."""
        done = "Splash computed 8 steps, 1.26 s a step"
        fp8 = "ComfyUI computes this: weight_dtype is fp8"
        idle = "This changes nothing: Splash does not compute this model"
        runs = [
            # The nodes that run anew, and what each says. 5 loads, 6 has the options.
            ({"5": done, "6": None}, {"5": done}),
            ({}, {"5": done}),  # all of it kept
            ({"5": fp8, "6": idle}, {"5": fp8, "6": idle}),
            ({"5": done, "6": None}, {"5": done}),
            ({"5": None}, {}),
        ]
        does = f"for (const nodes of {json.dumps([run for run, _ in runs])}) run(nodes), look();"
        self.assertEqual(says(does), [left for _, left in runs])

    def test_what_a_queued_workflow_says_stands_in_that_one_alone(self):
        z, qwen = "Splash computed 8 steps, 1.26 s a step", "Splash decoded in 0.52 s"
        does = f"""
            run({{ 2: "{z}" }}, "z"); // another than the one that lies open
            app.rootGraph.id = "z"; opened(); look();
            run({{ 2: "{qwen}" }}, "qwen"); look();
            app.rootGraph.id = "qwen"; opened(); look();
        """
        self.assertEqual(says(does), [{"2": z}, {"2": z}, {"2": qwen}])

    def test_a_notice_ends_with_the_full_stop_of_the_pages_language(self):
        said = 'send("splash.notice", { text: "It is slower" });'
        self.assertEqual(says(said), ["It is slower."])
        for each in self.in_chinese(["."]).values():
            self.assertEqual(each, ["。"])

    def test_what_a_loader_in_a_subgraph_says_stands_outside_too(self):
        model, prompt, pixels = (
            "Splash computed 8 steps, 1.26 s a step",
            "Splash computed the prompt in 0.57 s",
            "Splash decoded in 0.52 s",
        )
        slow = "ComfyUI computes this: weight_dtype is fp8"
        # 9 is the subgraph's node; what is in it loads, 9:4:1 in a subgraph of its own.
        first = {"9:4:1": prompt, "9:5": model, "9:6": pixels}
        does = f"""
            run({json.dumps(first)}); look();
            enter("9"); look();
            enter("9:4"); look();
            begin();
            says("9:5", {json.dumps(slow)}); look();
            enter(""); look();
            send("execution_success", {{}}); look();
            app.rootGraph.id = "another"; opened(); look();
            app.rootGraph.id = "w"; opened(); look();
        """
        after = {"9": f"{slow}\n{pixels}\n{prompt}"}
        self.assertEqual(
            says(does),
            [
                {"9": f"{pixels}\n{model}\n{prompt}"},
                {"9:4": prompt, "9:5": model, "9:6": pixels},
                {"9:4:1": prompt},
                {},  # what the other loaders said is of the run before
                {"9": slow},
                after,
                {},
                after,
            ],
        )


SHIPPED = sorted(comfyui.PLUGIN.glob("example_workflows/*.json"))


def workflows(does, listed=()):
    """What a program prints that has workflows.js in ComfyUI's page. listed: the templates."""
    program = """
        import { readFileSync } from "node:fs";
        let extension;
        const listed = JSON.parse(process.argv[2]);
        globalThis.api = { listed, async getWorkflowTemplates() { return this.listed; } };
        globalThis.app = { registerExtension: (one) => (extension = one) };
        globalThis.known = Promise.resolve();
        globalThis.localNote = (text) => `<${text}>`;
        const source = readFileSync(process.argv[1], "utf8").replace(/^import .*$/gm, "");
        await import("data:text/javascript," + encodeURIComponent(source));
    """
    script = f"{comfyui.PLUGIN}/web/workflows.js"
    return node(program + does, script, json.dumps(listed))


# ComfyUI's page, as far as notice.js knows it: which graph lies open, and the texts under its nodes.
SAYS = """
    import { readFileSync } from "node:fs";
    const events = new EventTarget(), under = new Map();
    let graph = "", extension; // by the id of the subgraph's node
    globalThis.api = {
      addEventListener: (name, does) => events.addEventListener(name, does),
      dispatchCustomEvent: (name, detail) => events.dispatchEvent(new CustomEvent(name, { detail })),
      fetchApi: async () => ({ json: async () => ({}) }),
    };
    globalThis.app = {
      canvas: { get subgraph() { return graph || undefined; }, canvas: new EventTarget() },
      extensionManager: {
        setting: { get: () => "en" },
        toast: { add: ({ detail }) => console.log(JSON.stringify(detail)) },
      },
      rootGraph: { id: "w" },
      registerExtension: (one) => (extension = one),
    };
    globalThis.setTimeout = (does) => does();
    globalThis.translated = (text) => text;
    const source = readFileSync(process.argv[1], "utf8").replace(/^import .*$/gm, "");
    await import("data:text/javascript," + encodeURIComponent(source));
    extension.setup();
    api.addEventListener("progress_text", ({ detail: { nodeId, text } }) => {
      const at = nodeId.lastIndexOf(":");
      if (text && (at < 0 || nodeId.slice(0, at) === graph)) under.set(nodeId, text);
    });
    const send = api.dispatchCustomEvent;
    const look = () => console.log(JSON.stringify(Object.fromEntries([...under].filter(([, text]) => text.trim()))));
    const enter = (id) => {
      graph = id;
      under.clear();
      app.canvas.canvas.dispatchEvent(new Event("litegraph:set-graph"));
    };
    const opened = () => (under.clear(), extension.afterLoadGraph());
    const says = (nodeId, text) => {
      send("executing", nodeId);
      if (!text) return;
      send("progress_text", { nodeId, text });
      send("splash.said", { nodeId, text });
    };
    const begin = (id = "w") => send("execution_start", { workflow_id: id }); // as ComfyUI's server names it
    const run = (nodes, id) => {
      begin(id);
      for (const [node, text] of Object.entries(nodes)) says(node, text);
      under.clear(); // as ComfyUI's page does at the end of a run
      send("execution_success", {});
    };
"""


def says(does):
    """What stands under the nodes each time that a program looks."""
    script = f"{comfyui.PLUGIN}/web/notice.js"
    return [json.loads(line) for line in node(SAYS + does, script)]
