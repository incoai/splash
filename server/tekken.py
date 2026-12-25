"""Mistral's v15 conversation encoding and byte-level streaming decoder."""

import json
from array import array
from pathlib import Path

import numpy as np
from llguidance.tiktoken import lltokenizer_from_encoding
from mistral_common.exceptions import (
    InvalidMessageStructureException,
    MistralCommonException,
)
from mistral_common.protocol.instruct.messages import Roles
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import MistralRequestValidatorV15
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.image import ImageEncoding
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
from tiktoken import Encoding
from tokenizers import Tokenizer, decoders, models

from .chat_format import TEKKEN, TEKKEN_AFTER_TOOL
from .chat_messages import media_urls
from .errors import APIError, remaining_request_time
from .frontend import Prompt, RenderedPrompt, _head_tokens


def _placeholder(_chunk):
    # Splash has validated the data URL. Keep the pixels in its image cache
    # until the engine requests them, just as for Jinja prompts.
    return ImageEncoding(tokens=[10], image=np.empty(0))


class _TekkenValidator(MistralRequestValidatorV15):
    def _validate_message_order(self, messages):
        # InstructTokenizerV15 encodes any SystemMessage in place as
        # [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]. Allow later system turns after
        # tool results and non-tool-call assistant turns (matching
        # server/chat_templates.py), while still rejecting system turns that
        # split a tool call from its tool results.
        previous = None
        for message in messages:
            if previous is not None:
                if previous.role == Roles.system:
                    expected = {Roles.user, Roles.assistant, Roles.system}
                elif previous.role == Roles.user:
                    expected = {Roles.assistant, Roles.system, Roles.user}
                elif previous.role == Roles.assistant:
                    expected = {Roles.assistant, Roles.user, Roles.tool}
                    if not previous.tool_calls:
                        expected.add(Roles.system)
                elif previous.role == Roles.tool:
                    expected = {
                        Roles.assistant,
                        Roles.tool,
                        Roles.user,
                        Roles.system,
                    }
                else:
                    raise InvalidMessageStructureException(
                        f"Unexpected role '{previous.role}'"
                    )
                if message.role not in expected:
                    raise InvalidMessageStructureException(
                        f"Unexpected role '{message.role}' after role '{previous.role}'"
                    )
            previous = message


class Tekken:
    frames_text_parts = False
    reads_effort = True
    reads_response_format = False
    needs_tool_call_id = True
    thinking_end = None
    effort_names = {
        "minimal": "low",
        "low": "low",
        "medium": "high",
        "high": "high",
        "xhigh": "max",
        "max": "max",
    }
    reasoning = {"thinks": False, "default": None, "efforts": ["low", "high", "max"]}

    def __init__(self, path: Path):
        mistral = MistralTokenizer.from_file(path)
        tok = mistral.instruct_tokenizer.tokenizer
        if (
            not isinstance(tok, Tekkenizer)
            or tok.version != "v15"
            or tok.num_special_tokens != 1000
        ):
            raise ValueError("expected Tekken v15 with 1000 special tokens")
        self.mistral = MistralTokenizer(
            mistral.instruct_tokenizer,
            validator=_TekkenValidator(mode=mistral.mode),
            request_normalizer=mistral._instruct_request_normalizer,
        )
        self.mistral.instruct_tokenizer.image_encoder = _placeholder
        self.tok = tok
        self.bos_token_id = tok.bos_id
        self.eos_token_id = tok.eos_id
        special = {tok.id_to_piece(i): i for i in range(tok.num_special_tokens)}
        if (
            (special.get(TEKKEN.think_open),) != TEKKEN_AFTER_TOOL.think_start_ids
            or [special.get(tag) for tag in ("[IMG]", "[IMG_BREAK]", "[IMG_END]")]
            != [10, 12, 13]
            or special.get("[AVAILABLE_TOOLS]") != 5
            or special.get(TEKKEN.call_syntax.name_close)
            != TEKKEN.call_syntax.name_close_id
            or special.get("[TOOL_CALLS]") != TEKKEN.call_open_id
            or special.get("[/THINK]") != TEKKEN.think_end_id
            or tok.eos_id != 2
        ):
            raise ValueError("unexpected Tekken control tokens")
        self.added_tokens_decoder = {index: text for text, index in special.items()}
        regular = {
            tok.id_to_byte_piece(i): i
            for i in range(tok.num_special_tokens, tok.n_words)
        }
        # The internal encoding starts its ranks at zero. Grammar masks and
        # the streaming decoder both address the model's actual vocabulary.
        self.encoding = Encoding(
            "tekken-v15",
            mergeable_ranks=regular,
            special_tokens=special,
            pat_str=tok._model._pat_str,
        )
        self.grammar = lltokenizer_from_encoding(
            self.encoding, n_vocab=tok.n_words, eos_token=tok.eos_id
        )
        # ByteLevel escapes nonprinting bytes and the space from U+0100.
        hidden = [i for i in range(256) if not chr(i).isprintable() or i == 32]
        table = {i: chr(256 + j) for j, i in enumerate(hidden)}
        vocab = {b.decode("latin1").translate(table): i for b, i in regular.items()}
        self.backend_tokenizer = Tokenizer(models.WordLevel(vocab=vocab | special))
        self.backend_tokenizer.decoder = decoders.ByteLevel()
        self._turn_openings = tuple(
            tuple(self.encode(text, add_special_tokens=False))
            for text in TEKKEN.turn_openings
        )

    def convert_tokens_to_ids(self, text):
        return self.tok.get_special_token(text)

    def get_vocab(self):
        return self.backend_tokenizer.get_vocab()

    def __len__(self):
        return self.tok.n_words

    def encode(self, text, *, add_special_tokens):
        # Only Splash's own controls use this method. User messages pass
        # through Mistral's encoder, which treats quoted controls as text.
        return self.encoding.encode(text, allowed_special="all")

    def __call__(self, text, *, add_special_tokens):
        return {"input_ids": self.tok.encode(text, bos=add_special_tokens, eos=False)}

    def decode(self, ids, **kwargs):
        return self.tok.decode(ids, SpecialTokenPolicy.KEEP)

    def select(self, tools):
        return self

    def describe(self):
        return "mistral-common Tekken v15"

    def status(self):
        return {"name": self.describe()}

    def render_unthinking(self, messages, deadline):
        """The prompt of a chat request with these text messages alone and
        effort none."""
        prompt = Prompt(
            messages=messages,
            tools=None,
            tool_policy=None,
            head_tools=None,
            reasoning_effort="none",
            response_schema=None,
            response_validator=None,
            preserve_thinking=None,
            enable_thinking=None,
            template_kwargs={},
            sent_effort=None,
            template_effort=None,
            response_format=None,
        )
        return self.render(prompt, deadline, self._turn_openings, True, [])

    def render(self, prompt, deadline, turn_openings, add_generation_prompt, images):
        effort = prompt.template_effort or prompt.reasoning_effort or "none"
        thinking = (
            effort != "none"
            if prompt.enable_thinking is None
            else prompt.enable_thinking
        )
        level = self.effort_names.get(effort, "low") if thinking else "low"
        remaining_request_time(deadline)
        try:
            messages = []
            for item in prompt.messages:
                # The frontend has already merged inline tool declarations.
                if "tools" in item:
                    continue
                message = {"role": item["role"], "content": item["content"]}
                if "tool_call_id" in item:
                    message["tool_call_id"] = item["tool_call_id"]
                # An assistant turn keeps its reasoning, as the model's own
                # template renders it: without it, each step of an agent loop
                # plans again from its tool calls alone.
                if item.get("reasoning_content"):
                    message["reasoning_content"] = item["reasoning_content"]
                if item.get("tool_calls"):
                    calls = []
                    for call in item["tool_calls"]:
                        if not call.get("id") or call["id"] == "null":
                            raise ValueError("tool calls require an id")
                        function = dict(call["function"])
                        if isinstance(function["arguments"], dict):
                            function["arguments"] = json.dumps(
                                function["arguments"], ensure_ascii=False
                            )
                        calls.append({**call, "function": function})
                    message["tool_calls"] = calls
                messages.append(message)
            request = ChatCompletionRequest.from_openai(
                messages, tools=prompt.tools or None, reasoning_effort=level
            )
            tokens = self.mistral.encode_chat_completion(request).tokens
        except (MistralCommonException, ValueError, TypeError) as error:
            raise APIError(
                400, "Invalid Mistral conversation", "invalid_messages"
            ) from error
        # V15 can go straight from [/TOOL_RESULTS] to [TOOL_CALLS].
        # Leave the opening to the model on that turn, not on user turns.
        suffix = []
        output_format = None
        if add_generation_prompt:
            if thinking and messages and messages[-1]["role"] == "tool":
                output_format = TEKKEN_AFTER_TOOL
            else:
                suffix.append(self.tok.get_special_token(TEKKEN.think_open))
                if not thinking:
                    suffix.append(TEKKEN.think_end_id)
        ids = tokens + suffix
        text = self.decode(ids)
        remaining_request_time(deadline)
        positions = [i for i, token in enumerate(ids) if token == 10]
        if len(positions) != len(images):
            raise APIError(400, "Unexpected image placeholders", "invalid_messages")
        return RenderedPrompt(
            text=text,
            tokens=array("I", ids),
            images=images,
            image_urls=media_urls(messages, "image_url"),
            image_positions=positions,
            thinking=thinking and bool(suffix),
            generation_prompt_tokens=len(suffix),
            head_tokens=_head_tokens(
                messages, prompt.tools, ids, self._turn_openings or turn_openings
            ),
            videos=[],
            video_urls=[],
            video_positions=[],
            answering=False,
            turn=None,
            output_format=output_format,
        )
