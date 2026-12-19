"""The serving benchmark's conversation gate against the server's own prompts:
its client reads a prompt's tokens from /apply-template and /tokenize
(clients.prompt_tokens), and its check judges a turn by the tokens two
prompts share (check.shared_tokens).

Each test serves every family's chat template (the upstream fixtures) over a
byte-level BPE tokenizer laid out as that family's is (test_quoted_tokens),
Qwen4's two templates among them, and the real tokenizer and template of
every model installed in this checkout."""

import functools
import json
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

from dev.benchmarks.serving import check, clients
from dev.tests import server_fixtures as fixtures
from dev.tests.server import test_quoted_tokens as quoted
from server.chat_format import QWEN

# What a scenario's requests say of reasoning: the agent's effort, the edit
# and drift scenarios' switch, and nothing, which leaves the template's own.
THINKING = {
    "on": {"reasoning_effort": "low"},
    "off": {"chat_template_kwargs": {"enable_thinking": False}},
    "default": {},
}
CORPUS = "\n".join(f"line {i}: the module's source" for i in range(4000))


@functools.cache
def families():
    """test_quoted_tokens' families, and Qwen4's two templates over a
    tokenizer laid out as Qwen4's is: it adds the tags as special tokens and
    normalizes nothing."""
    return (
        *quoted.served(),
        *(
            quoted.laid_out(
                name,
                QWEN,
                quoted.QWEN_SPECIAL + quoted.QWEN_TAGS,
                (),
                quoted.QWEN_SPLITS,
                nfc=False,
                vision=True,
            )
            for name in ("qwen4", "qwen4_gguf")
        ),
    )


class Reply:
    """A reply as the agent scenario's client holds it (clients.Stream): its
    text, its reasoning where it has any, and a read_file call of `part`."""

    def __init__(self, text, reasoning, part):
        self.text = [text]
        self.reasoning = [reasoning] if reasoning else []
        arguments = json.dumps({"part": part})
        self.calls = [
            {
                "id": f"call_{part}",
                "type": "function",
                "function": {"name": "read_file", "arguments": arguments},
            }
        ]

    message = clients.Stream.message


def replies(thinking, spelled=""):
    """Three replies of an agent, each a sentence and a call, with a
    reasoning where the request thinks; the second's sentence begins with
    `spelled`."""
    thought = "" if thinking == "off" else "Read the next part."
    return [
        Reply("Part 0 is next.", thought, 0),
        Reply(f"{spelled}Part 0 parses the arguments.", thought, 1),
        Reply("Part 1 formats the help.", thought, 2),
    ]


def shared(run):
    """The tokens each growing turn's one request shares with the previous
    one's, as the check counts them."""
    return [
        turn["requests"][0]["shared"]
        for _, turn in sorted(check.growing_turns(run).items())
    ]


class PromptTokenTests(TestCase):
    def prompts(self, family, thinking, replies):
        """The prompts of the agent scenario's conversation over `replies`,
        one before each reply and one after the last, as its client sends
        them to `family`'s server under THINKING's `thinking`: the tokens
        the client reads of each, and those the chat path prefills."""
        chat = clients.agent_conversation(clients.material(CORPUS, 0, 50), 0)
        prompts = []
        with quoted.family_server(family, fixtures.FakeRuntime()) as harness:
            port = harness.server.server_address[1]
            for turn in range(len(replies) + 1):
                body = json.loads(clients.agent_body("test-model", chat))
                del body["reasoning_effort"]
                body = json.dumps(body | THINKING[thinking])
                job = harness.app.prepare(json.loads(body), deadline=fixtures.FOREVER)
                prompts.append(
                    (clients.prompt_tokens(port, body), list(job.prompt_tokens))
                )
                if turn < len(replies):
                    part = clients.material(CORPUS, 1 + turn, 50)
                    chat += clients.agent_step(replies[turn], 0, turn, part)
        return prompts

    def test_the_client_reads_the_tokens_the_server_prefills(self):
        """A conversation that spells no tag: the tokens the client reads of
        each prompt are the chat path's own, for every family's template,
        with thinking on, off and at its default."""
        for family in families():
            for thinking in THINKING:
                with self.subTest(family.name, thinking=thinking):
                    for client, server in self.prompts(
                        family, thinking, replies(thinking)
                    ):
                        self.assertEqual(client, server)

    def test_a_tag_a_reply_spells_is_counted_as_the_server_counts_it(self):
        """The second reply spells the tag that opens the family's
        reasoning. From the prompt that holds it on, the server prefills
        more tokens than the client reads, the tag's characters for its one
        token, and the check judges every turn: each prompt shares the whole
        previous one, as the server counted it."""
        for family in families():
            for thinking in THINKING:
                with self.subTest(family.name, thinking=thinking):
                    tag = family.chat_format.think_open
                    prompts = self.prompts(family, thinking, replies(thinking, tag))
                    # As clients.Turns records each growing request.
                    requests = [
                        {
                            "kind": "request",
                            "turn": turn,
                            "turn_kind": "loop" if turn else "first",
                            "conv": 0,
                            "prompt": len(server),
                            "tokenized": len(client),
                            "shared": clients.shared_prefix(
                                prompts[turn - 1][0], client
                            )
                            if turn
                            else None,
                            "cached": 0,
                            "ttft_ms": 0,
                        }
                        for turn, (client, server) in enumerate(prompts)
                    ]
                    more = [r["prompt"] - r["tokenized"] for r in requests]
                    self.assertEqual(more[:2], [0, 0])
                    self.assertGreater(more[2], 0)
                    self.assertEqual(more[3], more[2])
                    run = SimpleNamespace(events=requests)
                    self.assertEqual(check.unjudged(run), [])
                    self.assertEqual(shared(run), [r["prompt"] for r in requests[:3]])

    def test_a_second_think_block_is_judged_from_the_next_turn_on(self):
        """The agent scenario against a server whose model opens a second
        think block in its first reply. The server returns that block's
        opening tag as text in the reply's content, and the client sends the
        reply back: the next prompts hold the tag as the characters a client
        sent. The check judges the run, each prompt sharing the whole
        previous one as the server counted it."""
        call = (
            "<tool_call>\n<function=read_file>\n<parameter=part>\n{}\n"
            "</parameter>\n</function>\n</tool_call>"
        )
        outputs = (
            "Read part 0.</think><think>Call the tool.\n</think>Reading part 0."
            + call.format(0),
            "Read part 1.</think>Part 0 parses the arguments." + call.format(1),
            "Read part 2.</think>Part 1 formats the help." + call.format(2),
        )
        # The tail ends once the cache has written nothing for 0.2 s.
        tail = mock.patch.multiple(
            clients,
            TAIL_QUIET_SECONDS=0.2,
            TAIL_LIMIT_SECONDS=5.0,
            TAIL_POLL_SECONDS=0.02,
        )
        for family in families():
            # The families whose generation prompt opens the reasoning: to
            # their format a think block's opening after it is text. The
            # replies are written in Qwen's tags, which Hy4-flash's format
            # (its own tags) reads as text throughout.
            if (
                not family.chat_format.prompt_switches_reasoning
                or family.chat_format.think_open != "<think>"
            ):
                continue
            encode = functools.partial(
                family.tokenizer.encode, add_special_tokens=False
            )
            runtime = fixtures.FakeRuntime(
                *(fixtures.Plan([encode(output)]) for output in outputs)
            )
            with (
                self.subTest(family.name),
                quoted.family_server(family, runtime) as harness,
                tempfile.TemporaryDirectory() as directory,
                tail,
            ):
                clients.run_agent(
                    harness.server.server_address[1],
                    directory,
                    "a",
                    conversations=1,
                    turns=3,
                    turn_tokens=50,
                    gap=0,
                    text=CORPUS,
                )
                run = check.Run(directory, "a")
                requests = [e for e in run.events if e["kind"] == "request"]
                # The second prompt holds the first reply: its own think
                # block and the generation prompt's open with the template's
                # tag, and the second block with the client's text.
                second = list(runtime.requests[1].frame.prompt_tokens)
                opening = family.added[family.chat_format.think_open]
                self.assertEqual(second.count(opening), 2)
                self.assertIn(
                    "<think>Call the tool.\nReading part 0.", family.decode(second)
                )
                more = [r["prompt"] - r["tokenized"] for r in requests]
                self.assertEqual(more[0], 0)
                self.assertGreater(more[1], 0)
                self.assertEqual(more[2], more[1])
                self.assertEqual(check.unjudged(run), [])
                self.assertEqual(shared(run), [r["prompt"] for r in requests[:2]])
