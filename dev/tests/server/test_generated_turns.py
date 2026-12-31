"""A next prompt holds the tokens the model generated."""

import json
import tempfile
from array import array
from pathlib import Path
from random import Random
from unittest import mock

from cryptography.fernet import Fernet

from dev.tests.server.test_quoted_tokens import served
from dev.tests.server_fixtures import FOREVER, FakeRuntime, HarnessTestCase, Plan
from server.replies import GeneratedTurns

READ = {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}
TOOLS = [{"type": "function", "function": READ}]
HEAD = [
    {"role": "system", "content": "Read the parser at once."},
    {"role": "user", "content": "Paris weather in metric units"},
]
# Past the length from which prompts are cached.
LONG = [HEAD[0], {"role": "user", "content": "Read the parser. " * 400}]
ANSWER = {
    "role": "assistant",
    "reasoning_content": "The parser opens a tool_call at once.\n\nRead it.",
    "content": "Read the parser at once: Größe, 中文.",
}
CALL = {"name": "read", "arguments": {"path": "the parser.py"}}
CALL = ANSWER | {"tool_calls": [{"id": "call_1", "type": "function", "function": CALL}]}
CALL_IN_REASONING = CALL | {"content": ""}
KEY = Fernet.generate_key()


class Conversation:
    """A model that splits its replies otherwise than the tokenizer does."""

    def __init__(self, case, family, path=None, messages=HEAD, key=KEY, **request):
        self.family, self.path, self.messages = family, path, list(messages)
        self.unwritten = ""
        self.runtime = FakeRuntime()
        self.harness = case.harness(
            self.runtime,
            tokenizer=family.tokenizer,
            chat_format=family.chat_format,
            max_context=1 << 20,
        )
        self.turns = self.harness.app.prompt_tokenizer.turns
        self.turns.persist(lambda: self.path, key)
        self.request = {
            "model": "test-model",
            "tools": TOOLS,
            "chat_template_kwargs": {"preserve_thinking": True},
            **request,
        }

    def generated(self, message):
        """What the model generates to say `message`; a call alone, in its reasoning."""
        chat_format, tokenizer = self.family.chat_format, self.family.tokenizer
        options = {"tools": TOOLS, "tokenize": False, "preserve_thinking": True}
        prompt = tokenizer.apply_chat_template(
            HEAD, add_generation_prompt=True, **options
        )
        text = tokenizer.apply_chat_template([*HEAD, message], **options)
        text = text.removeprefix(prompt)
        stops = (text.find(stop) for stop in chat_format.stop_tokens if stop in text)
        text = text[: min(stops, default=None)]
        thought, close, rest = text.partition(chat_format.think_close)
        if not message["content"]:
            self.unwritten, close, rest = close, "", rest.lstrip()
        encoded = tokenizer.encode(
            thought.rstrip() + " \n" + close + rest, add_special_tokens=False
        )
        tokens = []
        for token in encoded:
            spelled = [token]
            if token not in self.family.added.values():
                spelled = tokenizer.convert_tokens_to_ids(
                    list(tokenizer.convert_ids_to_tokens(token))
                )
            tokens += spelled
        return tokens

    def turn(self, message=ANSWER, **changes):
        """The model says `message`, which the client sends back with its `changes`."""
        tokens = self.generated(message)
        self.runtime.plans.append(Plan([tokens]))
        status, _, body = self.harness.request(
            "POST", "/v1/chat/completions", self.request | {"messages": self.messages}
        )
        assert status == 200, body
        self.messages.append(json.loads(body)["choices"][0]["message"] | changes)
        follows = {"role": "user", "content": "Read it at once."}
        if "tool_calls" in message:
            [call] = self.messages[-1]["tool_calls"]
            follows = {"role": "tool", "tool_call_id": call["id"], "content": "parser"}
        self.messages.append(follows)
        prompt = list(self.runtime.requests[-1].frame.prompt_tokens)
        return prompt, prompt + tokens

    def text_tokens(self):
        """The next prompt as the tokenizer splits its text, less an unwritten close."""
        rendered = self.harness.app.apply_template(
            self.request | {"messages": self.messages}, deadline=FOREVER
        )
        rendered = rendered.replace(self.unwritten, "", 1)
        return self.family.tokenizer.encode(rendered, add_special_tokens=False)


class GeneratedTurnsTests(HarnessTestCase):
    def setUp(self):
        self.family = next(each for each in served() if each.name == "qwen38")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "splash-replies")

    def restarted(self, before, **changes):
        return Conversation(self, self.family, self.path, before.messages, **changes)

    def assert_extends(self, conversation, held):
        text = self.family.decode(conversation.text_tokens())
        prompt, now = conversation.turn()
        self.assertEqual(prompt[: len(held)], held)
        self.assertEqual(self.family.decode(prompt).split(), text.split())
        return now

    def test_adapter_versions_isolate_replies_and_reopen_persisted_turns(self):
        conversation = Conversation(self, self.family, self.path)
        app = conversation.harness.app
        original = app.for_adapter_tokens({"version": "original"}).prompt_tokenizer
        replacement = app.for_adapter_tokens(
            {"version": "replacement"}
        ).prompt_tokenizer
        with (
            mock.patch("server.frontend.validate_tokenizer"),
            mock.patch("server.frontend.check_capabilities"),
            mock.patch("server.frontend.ConstraintFactory.table"),
        ):
            extended = app.for_adapter_tokens(
                {
                    "version": "original",
                    "first_added_token": len(app.tokenizer),
                    "added_tokens": ["<adapter-ordinary-token-isolation-123>"],
                }
            ).prompt_tokenizer
        base = app.prompt_tokenizer
        text = original.turns.opening
        turn = original.open_turn(text, original.encode(text), 0)
        generated = [
            token
            for char in "Read the parser at once."
            for token in original.tokens(char)
        ]
        expected = list(turn.tokens or ()) + generated
        original.turns.keep(turn, generated)
        complete = (
            text
            + self.family.decode(generated)
            + self.family.chat_format.stop_tokens[-1]
        )

        def found(tokenizer):
            return [
                list(tokens)
                for _, _, tokens in tokenizer.turns.find(
                    complete, 0, 0, tokenizer._parts
                )
            ]

        self.assertEqual(found(original), [expected])
        self.assertEqual(found(replacement), [])
        self.assertEqual(found(extended), [])
        self.assertEqual(found(base), [])
        encoded = original.encode(complete)
        self.assertNotEqual(encoded, replacement.encode(complete))
        self.assertEqual(replacement.encode(complete), base.encode(complete))
        self.assertEqual(extended.encode(complete), base.encode(complete))

        reopened = Conversation(self, self.family, self.path).harness.app
        same = reopened.for_adapter_tokens({"version": "original"}).prompt_tokenizer
        other = reopened.for_adapter_tokens({"version": "replacement"}).prompt_tokenizer
        self.assertEqual(found(same), [expected])
        self.assertEqual(found(other), [])
        self.assertEqual(found(reopened.prompt_tokenizer), [])
        self.assertEqual(same.encode(complete), encoded)
        self.assertEqual(other.encode(complete), replacement.encode(complete))

    def test_startup_adapter_reply_reuse_survives_restart_but_not_replacement(self):
        original = Conversation(self, self.family, self.path)
        original.harness.server.startup_adapter = True
        original.runtime.adapter_replies.extend([{"version": "startup:old"}, {}])
        _, held = original.turn()

        cases = (
            ("startup", "startup:old", True),
            ("startup", "startup:new", False),
            ("named", "named-version", False),
            ("base", None, False),
        )
        for selector, version, reuses in cases:
            with self.subTest(selector=selector, version=version):
                restarted = self.restarted(original)
                if selector == "startup":
                    restarted.harness.server.startup_adapter = True
                elif selector == "named":
                    restarted.request["lora_adapter"] = "example"
                if version is not None:
                    restarted.runtime.adapter_replies.extend([{"version": version}, {}])
                prompt, _ = restarted.turn()
                self.assertEqual(prompt[: len(held)] == held, reuses)

    def test_each_familys_next_prompt_extends_the_generated_tokens(self):
        for self.family in served():
            with self.subTest(self.family.name):
                conversation = Conversation(self, self.family)
                allowed = self.family.chat_format.calls_in_reasoning
                for message in [CALL_IN_REASONING] * allowed + [CALL, ANSWER]:
                    _, held = conversation.turn(message)
                    self.assert_extends(conversation, held)

    def test_a_turn_is_found_where_its_template_writes_it_otherwise(self):
        """Mistral 5's spaces a call's object in its own way."""
        self.family = next(each for each in served() if each.name == "nemochonk")
        [call] = CALL["tool_calls"]
        function = call["function"] | {"arguments": '{"path":"the parser.py"}'}
        message = CALL | {"tool_calls": [call | {"function": function}]}
        conversation = Conversation(self, self.family)
        held = []
        for each in (message, ANSWER, ANSWER):
            prompt, now = conversation.turn(each)
            self.assertEqual(prompt[: len(held)], held)
            held = now

    def test_a_changed_call_keeps_the_tokens_before_it(self):
        for self.family in served():
            chat_format = self.family.chat_format
            opens = self.family.added[chat_format.call_syntax.call_tag]
            allowed = chat_format.calls_in_reasoning
            for message in [CALL_IN_REASONING] * allowed + [CALL]:
                with self.subTest(self.family.name, content=message["content"]):
                    conversation = Conversation(self, self.family)
                    asked, held = conversation.turn(message)
                    [call] = conversation.messages[-2]["tool_calls"]
                    call["function"]["arguments"] = '{"path": "a changed name"}'
                    text = self.family.decode(conversation.text_tokens())
                    before = held[: len(held) - held[::-1].index(opens)]
                    sent = conversation.runtime.requests[-1].frame
                    self.assertGreater(sent.head_tokens, 0)
                    tag, *mark = sent.call_opening
                    mark = self.family.decode([at for at in mark if at < 1 << 31])
                    said, called = before[len(asked) : -1], held[len(before) - 1 :]
                    self.assertEqual(tag, opens)
                    self.assertNotIn(mark, self.family.decode(said))
                    self.assertIn(mark, self.family.decode(called))
                    prompt, _ = conversation.turn()
                    self.assertEqual(prompt[: len(before)], before)
                    self.assertEqual(self.family.decode(prompt).split(), text.split())
                    self.assertIn("a changed name", text)

    def test_an_argument_changed_at_its_ends_reads_as_sent(self):
        path = "  the parser.py\n"
        [call] = CALL["tool_calls"]
        function = call["function"] | {"arguments": {"path": path}}
        message = CALL | {"tool_calls": [call | {"function": function}]}
        for self.family in served():
            with self.subTest(self.family.name):
                conversation = Conversation(self, self.family)
                _, held = conversation.turn(message)
                [call] = conversation.messages[-2]["tool_calls"]
                self.assert_extends(conversation, held)
                call["function"]["arguments"] = json.dumps({"path": path.strip()})
                prompt = self.family.decode(conversation.turn()[0])
                self.assertNotIn(path[:-1], prompt)

    def test_random_histories_read_as_their_text(self):
        random, kept = Random(1), 0
        for self.family in served():
            tokenizer = Conversation(self, self.family).harness.app.prompt_tokenizer
            turns, stop = tokenizer.turns, self.family.chat_format.stop_tokens[-1]
            tags = [
                tag for tag in self.family.chat_format.tags if tag in self.family.added
            ]
            for _ in range(20):
                text = ""
                for _ in range(8):
                    text += turns.opening or turns.tags[0]
                    turn = tokenizer.open_turn(text, tokenizer.encode(text), 0)
                    parts = random.choices(
                        (*["t1", " ", "\n\n", "中"] * 3, *tags), k=12
                    )
                    tokens = [each for part in parts for each in tokenizer.tokens(part)]
                    turns.keep(turn, tokens)
                    if random.random() < 0.5:
                        parts[random.randrange(12)] = random.choice(("t2", "", "\n"))
                    text += "".join(parts) + stop
                encoded = tokenizer.encode(text)
                kept += list(encoded) != tokenizer.tokens(text)
                read = self.family.decode(encoded)
                self.assertEqual("".join(read.split()), "".join(text.split()))
        self.assertGreater(kept, 50)

    def test_a_reply_the_client_got_otherwise_encodes_as_its_text(self):
        for name, request, changes in (
            ("changed", {}, {"content": "Read the parser at once!"}),
            ("cut at a stop sequence", {"stop": ["Größe"]}, {}),
            ("of another cache salt", {"cache_salt": "one"}, {}),
        ):
            with self.subTest(name):
                conversation = Conversation(self, self.family, **request)
                conversation.turn(**changes)
                conversation.request["cache_salt"] = "two"
                text = conversation.text_tokens()
                self.assertEqual(conversation.turn()[0], text)

    def test_a_restart_takes_back_what_the_file_holds(self):
        # Flint's prompt leaves the model its whole turn, which may then hold no token.
        self.family = next(each for each in served() if each.name == "flint")
        for name, damage, lost in (
            ("whole", lambda data: data, False),
            ("cut", lambda data: data[:-3], True),
        ):
            with self.subTest(name):
                self.path.unlink(missing_ok=True)
                quoting = [{"role": "user", "content": "What does <think> open?"}]
                before = Conversation(self, self.family, self.path, quoting)
                before.runtime.plans.append(Plan())
                empty = before.request | {"messages": before.messages}
                before.harness.request("POST", "/v1/chat/completions", empty)
                _, first = before.turn(CALL)
                _, second = before.turn()
                self.path.write_bytes(damage(self.path.read_bytes()))
                with mock.patch("server.tokenization.QUOTE", "__another_process__"):
                    after = self.restarted(before)
                    prompt, held = after.turn()
                self.assertEqual(prompt[: len(first)], first)
                self.assertEqual(prompt[: len(second)] != second, lost)
                self.assert_extends(self.restarted(after), held)
                self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_the_file_holds_no_token_as_it_is_and_nothing_for_another_key(self):
        before = Conversation(self, self.family, self.path)
        prompt, held = before.turn()
        tokens = array("I", held[len(prompt) :]).tobytes()
        self.assertGreater(len(tokens), 16)
        written = self.path.read_bytes()
        for at in range(0, len(tokens) - 15, 4):
            self.assertNotIn(tokens[at : at + 16], written)
        self.assertEqual(len(self.restarted(before).turns.kept), 1)
        other = self.restarted(before, key=Fernet.generate_key())
        self.assertFalse(other.turns.kept)
        self.assertEqual(self.path.read_bytes(), b"Splash replies 2\n")

    def test_a_changed_byte_loses_its_turn_and_those_after_it(self):
        before = Conversation(self, self.family, self.path)
        ends = []
        for _ in range(3):
            _, held = before.turn()
            ends.append(self.path.stat().st_size)
        whole = self.path.read_bytes()
        # The second turn's last byte; the third's length, then past the file's end.
        for at, kept in ((ends[1] - 1, 1), (ends[1] + 2, 2)):
            with self.subTest(at):
                written = bytearray(whole)
                written[at] ^= 1
                self.path.write_bytes(written)
                self.assertEqual(len(self.restarted(before).turns.kept), kept)
                self.assertEqual(self.path.stat().st_size, ends[kept - 1])

    def test_a_cached_prompt_s_digest_gives_the_keys_of_the_whole_text(self):
        before = Conversation(self, self.family, self.path, LONG)
        before.turn(CALL)
        before.turn()
        before.messages[2]["content"] = "Read."
        _, held = before.turn()
        self.assertEqual(before.harness.app.prompt_tokenizer.hits, 2)
        self.assert_extends(self.restarted(before), held)

    def test_a_count_that_ends_with_the_reply_keeps_its_tokens(self):
        for self.family in served():
            with self.subTest(self.family.name):
                conversation = Conversation(self, self.family, messages=LONG)
                _, held = conversation.turn(CALL)
                conversation.harness.post(
                    "/v1/chat/completions/count_tokens",
                    conversation.request | {"messages": conversation.messages[:-1]},
                )
                self.assert_extends(conversation, held)

    def test_a_file_a_power_cut_or_another_version_left_starts_again(self):
        for content in (b"", b"Splash repl", b"Splash replies 1\n" + b"x" * 5000):
            with self.subTest(content[:20]):
                self.path.write_bytes(content)
                before = Conversation(self, self.family, self.path)
                _, held = before.turn()
                self.assert_extends(self.restarted(before), held)

    def test_memory_and_file_keep_to_the_budget(self):
        with mock.patch.object(GeneratedTurns, "BUDGET_BYTES", 2000):
            conversation = Conversation(self, self.family, self.path)
            for _ in range(20):
                _, held = conversation.turn()
                self.assertLessEqual(conversation.turns.kept.bytes, 2000)
                self.assertLessEqual(self.path.stat().st_size, 4000)
            self.assert_extends(conversation, held)

    def test_a_failed_write_is_made_good_by_the_next(self):
        before = Conversation(self, self.family, self.path)
        before.turn(CALL)
        self.path.chmod(0o400)
        with mock.patch("server.replies.print_status") as printed:
            before.turn()
            before.turn()
        printed.assert_called_once()
        self.path.chmod(0o600)
        _, held = before.turn()
        self.assert_extends(self.restarted(before), held)

    def test_the_file_follows_the_engine_that_serves(self):
        for removed in (False, True):
            with self.subTest(removed=removed):
                before = Conversation(self, self.family, self.path)
                before.turn(CALL)
                written = self.path.read_bytes()
                before.path = None
                before.turn()
                self.assertEqual(self.path.read_bytes(), written)
                if removed:
                    self.path.unlink()
                before.path = self.path
                _, held = before.turn()
                self.assert_extends(self.restarted(before), held)

    def test_a_file_that_a_relaunched_engine_brings_gives_its_turns(self):
        for during in (False, True):
            with self.subTest(during_a_reply=during):
                before = Conversation(self, self.family, self.path, LONG)
                _, held = before.turn()
                after = Conversation(self, self.family, None, before.messages)
                sent = after.runtime.requests
                if during:
                    after.turns.place = lambda: self.path if sent else None
                after.turn()
                after.path = self.path
                held = self.assert_extends(after, held)
                self.assert_extends(self.restarted(after), held)
