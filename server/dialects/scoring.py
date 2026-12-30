# SemIf direct-options prompt and helpers:
# https://github.com/TheoLeeCJ/SemIf
# MIT License
# Copyright (c) 2026 TheoLeeCJ
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Judgments and System One. Finite options use SemIf's direct-options-v1
prompt and single-token logits. Only a box generates a constrained answer."""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import string
from array import array
from dataclasses import dataclass

from .. import request_fields
from ..chat_messages import VISION_UNAVAILABLE, media_content, media_urls
from ..chat_templates import render_chat_template, template_options
from ..errors import (
    APIError,
    ContextLengthError,
    ErrorDialect,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from ..protocol import MAX_SCORE_TOKENS
from ..tokenization import tokenizable, unquoted

LETTERS = "ABCDEFGHIJKLMNOP"
DIRECT_SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one "
    "listed option. Respond with only its uppercase letter, with no explanation "
    "or reasoning."
)
SYSTEMONE_SYSTEM = DIRECT_SYSTEM.replace("uppercase letter", "uppercase slot")
PROMPT_VERSION = "direct-options-v1"
READOUT = (
    "native full-vocabulary last-position logits restricted to declared answer slots"
)
PROBABILITY_STATUS = "conditional option score; uncalibrated as decision confidence"
# A batch prepares all of its questions before the first inference and shares one deadline, so it has caps of its own.
MAX_SYSTEMONE_QUESTIONS = 64
MAX_SYSTEMONE_TOTAL_TOKENS = 1 << 20
_MAX_SCORE_LEVELS = 10
_MAX_INPUT_DEPTH = 64
_MAX_ERROR_MESSAGE = 1024
# A cached state must be on a complete page (KvCache::pageTokens).
_PAGE_TOKENS = 32


class ScoringUnsupported(RuntimeError):
    """The served tokenizer cannot express exact single-token answer slots."""


def validate_row(row):
    """SemIf semif_phase1.core.validate_row, verbatim."""
    required = {"id", "state", "question", "options"}
    if not required <= row.keys():
        raise ValueError(f"Row is missing fields: {sorted(required - row.keys())}")
    if not all(isinstance(row[key], str) and row[key] for key in ("id", "question")):
        raise ValueError("id and question must be nonempty strings")
    state = row["state"]
    if not isinstance(state, (str, dict, list)) or not state:
        raise ValueError("state must be a nonempty string, object, or array")
    try:
        json.dumps(state, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("state must be finite JSON-compatible data") from error
    options = row["options"]
    if not isinstance(options, list) or not 2 <= len(options) <= len(LETTERS):
        raise ValueError("options must contain 2-16 entries")
    ids = []
    for option in options:
        if (
            not isinstance(option, dict)
            or not isinstance(option.get("id"), str)
            or not isinstance(option.get("description"), str)
        ):
            raise ValueError("Each option needs string id and description fields")
        ids.append(option["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Option IDs must be unique")


def judgment_messages(row):
    """SemIf semif_phase1.core.direct_messages, verbatim."""
    payload = {
        "evidence": row["state"],
        "criterion": row["question"],
        "options": [
            {"letter": LETTERS[index], "description": option["description"]}
            for index, option in enumerate(row["options"])
        ],
    }
    return [
        {"role": "system", "content": DIRECT_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def softmax(values):
    """SemIf semif_phase1.core.softmax, verbatim."""
    if len(values) < 2 or any(not math.isfinite(value) for value in values):
        raise ValueError("Need at least two finite scores")
    maximum = max(values)
    weights = [math.exp(value - maximum) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


def digest(text):
    """SemIf semif_phase1.core.digest, verbatim."""
    return hashlib.sha256(text.encode()).hexdigest()


def _confidence(kind, probabilities):
    """System One's concentration measure. Only a score has ordered levels."""
    n = len(probabilities)
    if n == 1:
        return 1.0
    peak = max(probabilities)
    if kind == "choice":
        return max(0.0, (n * peak - 1) / (n - 1))
    mode = probabilities.index(peak)
    spread = sum(p * abs(i - mode) for i, p in enumerate(probabilities))
    uniform = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return max(0.0, 1.0 - spread / uniform)


@functools.cache
def slot_labels(tokenizer):
    """Single-token answer slots sorted by (length, label); every use still checks the prompt."""
    labels = []
    for length in (1, 2, 3):
        for letters in itertools.product(string.ascii_uppercase, repeat=length):
            label = "".join(letters)
            encoded = tokenizer.encode(label, add_special_tokens=False)
            if len(encoded) == 1 and tokenizer.decode(encoded) == label:
                labels.append(label)
                if len(labels) >= MAX_SCORE_TOKENS:
                    return tuple(labels)
    return tuple(labels)


def encode_prompt(
    prompt_tokenizer,
    chat_template,
    messages,
    labels,
    *,
    chat_format,
    admit,
    checkpoint,
):
    """The prompt's ids, its answer-slot ids and the text the model reads, as SemIf's semif_phase1.direct.encode_prompt.
    `admit` gets the token count before the slot checks, `checkpoint` runs once per slot; either may raise to stop."""
    tokenizer = prompt_tokenizer.tokenizer
    # Quoted, so that evidence which spells a turn's end stays evidence.
    quoted = prompt_tokenizer.quote(messages)
    rendered, _ = render_chat_template(
        tokenizer,
        quoted,
        {
            "chat_template": chat_template,
            "tokenize": False,
            **template_options(
                reasoning_effort="none",
                preserve_thinking=None,
                tools=None,
                add_generation_prompt=True,
            ),
        },
    )
    # A template's context and macros can hold each other until collection.
    # Release any image URLs before a batch prepares its next question.
    for message in quoted:
        message.clear()
    # Past an empty reasoning block and the answer's opening frame, where the format has them, the model answers.
    answer = ""
    if chat_format.opens_own_reasoning:
        answer += chat_format.think_open + chat_format.think_close
    if chat_format.text_frames:
        answer += chat_format.text_frames[0]
    rendered += answer.removeprefix(chat_format.prompt_opens)
    head, tail = prompt_tokenizer.split(tokenizable(rendered))
    tail_ids = prompt_tokenizer.tokens(tail)
    ids = array("I", head + tail_ids)
    if not ids:
        raise ScoringUnsupported("the tokenizer produced an empty prompt")
    slots = []
    for label in labels:
        encoded = tokenizer.encode(label, add_special_tokens=False)
        if len(encoded) != 1 or tokenizer.decode(encoded) != label:
            raise ScoringUnsupported(
                f"answer slot {label!r} is not one exact round-trip token"
            )
        slots.append(encoded[0])
    admit(len(ids))
    # A label can change only the tokens past the last message boundary, which encode on their own.
    for label, token in zip(labels, slots):
        checkpoint()
        if prompt_tokenizer.tokens(tail + label) != tail_ids + [token]:
            raise ScoringUnsupported(
                f"answer boundary changes tokenization for slot {label!r}"
            )
    return ids, slots, unquoted(tokenizable(rendered))


def judgment_response(model, row, job, result, prompt_sha256):
    logits = list(result.option_logits)
    return {
        "id": row["id"],
        "option_ids": [option["id"] for option in row["options"]],
        "probabilities": softmax(logits),
        "option_logits": logits,
        "input_tokens": result.prompt_tokens,
        "answer_token_ids": list(job.score_tokens),
        "prompt_sha256": prompt_sha256,
        "prompt_version": PROMPT_VERSION,
        "model": {"id": model},
        "readout": READOUT,
        "probability_status": PROBABILITY_STATUS,
        "forward_seconds": result.start_to_first_token_ms / 1000.0,
        "total_seconds": result.request_wall_ms / 1000.0,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": 0,
            "total_tokens": result.prompt_tokens,
        },
    }


@dataclass(frozen=True)
class SystemOneQuestion:
    kind: str
    instructions: object
    labels: tuple
    descriptions: tuple


_QUESTION_TYPES = {"noul", "choice", "score", "box"}
_QUESTION_FIELDS = {"type", "instructions", "criteria"}
# Clients may send temperature. Scores use logits and a box always uses greedy decoding.
_SYSTEMONE_FIELDS = {
    "model",
    "state",
    "questions",
    "assets",
    "timeout",
    "priority",
    "cache_salt",
    "temperature",
}


def _unsupported_fields(loc, value, fields):
    """An error for each field the endpoint does not read, which would otherwise be dropped without a word."""
    return [
        field_error([*loc, name], "unsupported field", "extra_forbidden")
        for name in value
        if name not in fields
    ]


def _json_description(value):
    return value is None or isinstance(value, (str, dict, list))


def _check_nesting(field, value, depth=0):
    """TypeSafe counts containers from the field, excluding the request and question."""
    if not isinstance(value, (dict, list)):
        return
    if depth >= _MAX_INPUT_DEPTH:
        raise APIError(400, f"{field} nests deeper than {_MAX_INPUT_DEPTH} levels")
    for item in value.values() if isinstance(value, dict) else value:
        if isinstance(item, (dict, list)):
            _check_nesting(field, item, depth + 1)


def _question_spec(qid, question):
    """Returns (spec, error details)."""
    loc = ["questions", qid]
    if not isinstance(question, dict):
        return None, [field_error(loc, "question must be an object", "model_type")]
    # Some clients send null for every unset field.
    question = {key: value for key, value in question.items() if value is not None}
    details = _unsupported_fields(loc, question, _QUESTION_FIELDS)

    def refuse(field, message):
        details.append(field_error([*loc, field], message))

    kind = question.get("type")
    if not isinstance(kind, str) or kind not in _QUESTION_TYPES:
        refuse("type", "type must be noul, choice, score, or box")
        return None, details
    instructions = question.get("instructions")
    _check_nesting("instructions", instructions)
    if not _json_description(instructions):
        refuse("instructions", "instructions must be a string, object, or array")
    criteria = question.get("criteria")
    _check_nesting("criteria", criteria)
    labels = descriptions = None
    if kind == "box":
        if criteria is not None:
            refuse("criteria", "box takes no criteria")
        labels = descriptions = ()
    elif kind == "noul":
        labels = ("true", "false")
        criteria = {} if criteria is None else criteria
        mapped = isinstance(criteria, dict)
        if not mapped or not all(
            _json_description(criteria.get(label)) for label in labels
        ):
            refuse(
                "criteria",
                "noul criteria must map true/false to a string, object, array, or null",
            )
        if mapped:
            details.extend(_unsupported_fields([*loc, "criteria"], criteria, labels))
            descriptions = tuple(
                label if criteria.get(label) is None else criteria[label]
                for label in labels
            )
    elif kind == "choice":
        if not isinstance(criteria, dict) or not criteria:
            refuse(
                "criteria",
                "choice criteria must be a nonempty object mapping labels "
                "to descriptions",
            )
        elif len(criteria) > MAX_SCORE_TOKENS:
            refuse("criteria", f"choice supports at most {MAX_SCORE_TOKENS} options")
        elif not all(map(_json_description, criteria.values())):
            refuse(
                "criteria",
                "choice descriptions must be strings, objects, arrays, or null",
            )
        else:
            labels = tuple(criteria)
            descriptions = tuple(
                label if value is None else value for label, value in criteria.items()
            )
    else:
        if not isinstance(criteria, list) or not criteria:
            refuse(
                "criteria",
                "score criteria must be a nonempty array of level descriptions",
            )
        elif len(criteria) > _MAX_SCORE_LEVELS:
            refuse("criteria", f"score supports at most {_MAX_SCORE_LEVELS} levels")
        elif not all(isinstance(value, (str, dict, list)) for value in criteria):
            refuse("criteria", "score descriptions must be strings, objects, or arrays")
        else:
            labels = tuple(str(index) for index in range(len(criteria)))
            descriptions = tuple(criteria)
    if details:
        return None, details
    return SystemOneQuestion(kind, instructions, labels, descriptions), []


def validate_systemone(body):
    """Returns (state, [(question_id, spec), ...], details); the caller must raise when details is nonempty."""
    for name in body:
        if name not in _SYSTEMONE_FIELDS:
            raise APIError(400, f"Unknown top-level field: {name[:_MAX_ERROR_MESSAGE]}")
    details = []
    state = body.get("state")
    _check_nesting("state", state)
    if state is None:
        details.append(field_error(["state"], "field required", "missing"))
    elif not isinstance(state, (str, dict, list)):
        details.append(
            field_error(["state"], "state must be a string, object, or array")
        )
    assets = body.get("assets")
    if "assets" in body and (not isinstance(assets, dict) or not assets):
        details.append(field_error(["assets"], "assets must be a nonempty object"))
    questions = body.get("questions")
    specs = []
    if questions is None:
        details.append(field_error(["questions"], "field required", "missing"))
    elif not isinstance(questions, dict) or not questions:
        details.append(
            field_error(["questions"], "questions must be a nonempty object")
        )
    elif len(questions) > MAX_SYSTEMONE_QUESTIONS:
        details.append(
            field_error(
                ["questions"],
                f"questions must contain at most {MAX_SYSTEMONE_QUESTIONS} entries",
            )
        )
    else:
        for qid, question in questions.items():
            spec, errors = _question_spec(qid, question)
            details.extend(errors)
            specs.append((qid, spec))
    return state, specs, details


def systemone_messages(state, spec, slots, *, assets=None, criteria=None):
    """Structured instructions and descriptions stay JSON values in the payload."""
    if assets is not None:
        return _image_messages(state, spec, slots, assets, criteria)
    options = [
        {"slot": slot, "label": label, "description": description}
        for slot, label, description in zip(slots, spec.labels, spec.descriptions)
    ]
    payload = {"evidence": state}
    if spec.instructions is not None:
        payload["criterion"] = spec.instructions
    payload["options"] = options
    return [
        {"role": "system", "content": SYSTEMONE_SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _image_messages(state, spec, slots, assets, criteria):
    """Interleave images only in supplied values. A generated slot, a
    label, or a label copied as a default description is always text."""
    parts = []
    text = ['{"evidence": ']

    def value(item):
        for part in assets.parts(item):
            if part["type"] == "text":
                text.append(part["text"])
            else:
                if text:
                    parts.append({"type": "text", "text": "".join(text)})
                    text.clear()
                parts.append(part)

    value(state)
    if spec.instructions is not None:
        text.append(', "criterion": ')
        value(spec.instructions)
    text.append(', "options": [')
    for i, (slot, label, description) in enumerate(
        zip(slots, spec.labels, spec.descriptions, strict=True)
    ):
        if i:
            text.append(", ")
        option = json.dumps({"slot": slot, "label": label}, ensure_ascii=False)
        text.append(option[:-1] + ', "description": ')
        if spec.kind == "score" or (criteria or {}).get(label) is not None:
            value(description)
        else:
            text.append(json.dumps(description, ensure_ascii=False))
        text.append("}")
    text.append("]}")
    parts.append({"type": "text", "text": "".join(text)})
    return [
        {"role": "system", "content": SYSTEMONE_SYSTEM},
        {"role": "user", "content": media_content(parts, apart=False)},
    ]


def systemone_answer(spec, probabilities):
    if spec.kind == "noul":
        return {"type": "noul", "noul": probabilities[0]}
    if spec.kind == "choice":
        answer = {"choice": spec.labels[probabilities.index(max(probabilities))]}
    else:
        answer = {
            "score": sum(level * share for level, share in enumerate(probabilities)),
            "legend": dict(zip(spec.labels, spec.descriptions)),
        }
    return {
        "type": spec.kind,
        **answer,
        "probabilities": dict(zip(spec.labels, probabilities)),
        "confidence": _confidence(spec.kind, probabilities),
    }


# TypeSafe's SDK reads a fresh request id in this header.
REQUEST_ID_HEADER = "x-typesafe-request-id"


class SystemOneErrors(ErrorDialect):
    """TypeSafe uses an object for bad requests, a list for field errors and 529 for overload."""

    def answer(self, error):
        if isinstance(error, RequestValidationError):
            return 422, "unprocessable_entity", {"detail": error.details}
        if error.status == 400:
            message = error.message
            if len(message) > _MAX_ERROR_MESSAGE:
                message = message[: _MAX_ERROR_MESSAGE - 1] + "…"
            detail = {"message": message}
            if isinstance(error, ContextLengthError):
                detail["code"] = "max_tokens_exceeded"
            elif error.code != "invalid_request_error":
                detail["code"] = error.code
            return 400, error.code, {"detail": detail}
        status, code, payload = super().answer(error)
        return 529 if status == 503 else status, code, payload


ERRORS = SystemOneErrors()


def typed_models(models):
    """The "models" entries that TypeSafe's SDK reads in the model list."""
    return [
        {
            "name": item["id"],
            "description": "Splash resident model",
            "release_date": "",
        }
        for item in models
    ]


def post_judgments(exchange, body, deadline):
    app = exchange.app
    job, prompt_sha256 = prepare_judgment(
        app, body, deadline=deadline, disconnected=exchange.client_disconnected
    )
    exchange.submit(job)
    result = await_done(exchange, job)
    exchange.send_json(
        200, judgment_response(app.response_model, body, job, result, prompt_sha256)
    )


def post_systemone(exchange, body, deadline, *, files=None):
    answers = {}
    input_tokens = output_tokens = 0
    entries = prepare_systemone(
        exchange.app,
        body,
        deadline=deadline,
        disconnected=exchange.client_disconnected,
        files=files,
        reserve=exchange.reserve_input,
        retain=exchange.retain_images,
    )
    for qid, spec, job in entries:
        if job is None:
            # A sole option is certain, without inference.
            answers[qid] = systemone_answer(spec, [1.0])
            continue
        # One job at a time keeps the queue bound, and later questions reuse the prefix of the state.
        exchange.submit(job)
        if spec.kind == "box":
            from ..systemone_box import read_box

            answers[qid], result = read_box(exchange, job)
            output_tokens += result.completion_tokens
        else:
            result = await_done(exchange, job)
            answers[qid] = systemone_answer(spec, softmax(result.option_logits))
        input_tokens += result.prompt_tokens
    exchange.send_json(
        200,
        {
            "model": exchange.app.response_model,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    )


def await_done(exchange, job):
    """A score job emits only start and done."""
    while (event := exchange.next_event(job))[0] != "done":
        pass
    return event[1]


def _preparation_checkpoint(deadline, disconnected):
    """Returns a check that raises once the deadline passed or the client left."""

    def checkpoint():
        remaining_request_time(deadline)
        if disconnected():
            raise ConnectionResetError("client disconnected during preparation")

    return checkpoint


def _encode_score_prompt(
    app,
    messages,
    labels,
    checkpoint,
    what,
    admit=lambda prompt_tokens: None,
    *,
    extra_tokens=0,
):
    """Encodes a prompt within the context; a render failure is the request's error, as its input drives the template."""

    def fits(prompt_tokens):
        checkpoint()
        prompt_tokens += extra_tokens
        if prompt_tokens > app.max_context:
            raise ContextLengthError(prompt_tokens, app.max_context)
        admit(prompt_tokens)

    try:
        return encode_prompt(
            app.prompt_tokenizer,
            app.chat_templates.select(None).source,
            messages,
            labels,
            chat_format=app.chat_format,
            admit=fits,
            checkpoint=checkpoint,
        )
    except ScoringUnsupported as error:
        raise APIError(500, str(error), "scoring_unsupported") from error
    except (APIError, ConnectionResetError):
        # The request's own limits, deadline or client ended the preparation.
        raise
    except BaseException as error:
        raise APIError(400, f"{what} prompt could not be rendered") from error


def prepare_judgment(app, body, *, deadline, disconnected):
    """Returns the score job and the digest of its prompt."""
    unknown = sorted(
        set(body)
        - {
            "id",
            "state",
            "question",
            "options",
            "model",
            "timeout",
            "priority",
            "cache_salt",
        }
    )
    if unknown:
        raise APIError(400, f"unsupported fields: {', '.join(unknown)}")
    app.check_model(body)
    try:
        validate_row(body)
    except ValueError as error:
        raise APIError(400, str(error)) from error
    priority = request_fields.priority(body)
    cache_salt = request_fields.cache_salt(body)
    checkpoint = _preparation_checkpoint(deadline, disconnected)
    labels = LETTERS[: len(body["options"])]
    with app.preparation(deadline):
        tokens, slots, prompt = _encode_score_prompt(
            app, judgment_messages(body), labels, checkpoint, "judgment"
        )
        job = app.score_job(tokens, slots, deadline, priority, cache_salt)
    return job, digest(prompt)


def _question_job(
    app, messages, labels, deadline, priority, cache_salt, checkpoint, admit
):
    urls = media_urls(messages, "image_url")
    images = (
        app._prepare_images(messages, deadline, check_context=False) if urls else ()
    )
    tokens, slot_ids, _ = _encode_score_prompt(
        app,
        messages,
        labels,
        checkpoint,
        "question",
        admit,
        extra_tokens=app._image_token_count((), images) if images else 0,
    )
    if not images:
        return app.score_job(tokens, slot_ids, deadline, priority, cache_salt)
    pad = app.tokenizer.convert_tokens_to_ids(app.chat_format.image_pad)
    positions = [i for i, token in enumerate(tokens) if token == pad]
    if len(positions) != len(images):
        raise APIError(400, "image count does not match the rendered template")
    tokens, spans, _ = app._expand_image_pads(
        tokens, images, positions, output_reserve=0
    )
    return app.score_job(
        tokens,
        slot_ids,
        deadline,
        priority,
        cache_salt,
        image_spans=spans,
        pixel_provider=functools.partial(app._image_pixels, urls),
        image_source_bytes=sum(map(len, urls)),
    )


def _keep_image_prefix(job, state_images):
    # Reusing image KV also needs the recurrent state. Prefer the last
    # shared image, even when the question brings its own examples.
    if job.image_spans:
        # Without an image in state the question's last image is the only hint.
        last = job.image_spans[state_images - 1]
        end = last.offset + last.tokens
        page = (end + _PAGE_TOKENS - 1) // _PAGE_TOKENS * _PAGE_TOKENS
        if page < len(job.prompt_tokens):
            job.head_tokens = page


def prepare_systemone(
    app,
    body,
    *,
    deadline,
    disconnected,
    files=None,
    reserve=lambda size: None,
    retain=None,
):
    """Returns (question id, spec, job) for each question; the job is None where the spec alone answers."""
    details = []
    model = body.get("model")
    if not isinstance(model, str) or not model:
        details.append(field_error(["model"], "field required", "missing"))
    elif not app.accepts_model(model):
        raise APIError(400, f"Unknown model: {model[:_MAX_ERROR_MESSAGE]}")
    state, specs, question_details = validate_systemone(body)
    details.extend(question_details)
    # Some clients write null for every optional field they leave unset.
    body = {key: value for key, value in body.items() if value is not None}
    try:
        priority = request_fields.priority(body)
    except APIError as error:
        details.append(field_error(["priority"], error.message))
    try:
        cache_salt = request_fields.cache_salt(body)
    except APIError as error:
        details.append(field_error(["cache_salt"], error.message))
    if details:
        raise RequestValidationError(details)
    jobs = []
    total_tokens = 0
    checkpoint = _preparation_checkpoint(deadline, disconnected)
    assets = None
    with app.preparation(deadline) as without_slot:
        if "assets" in body or files:
            from ..systemone_images import Assets

            if not app.vision:
                raise APIError(400, VISION_UNAVAILABLE)
            assets = Assets(
                body.get("assets"),
                files or {},
                reserve=reserve,
                checkpoint=checkpoint,
                cache=app.systemone_uploads,
                cache_salt=cache_salt,
            )
            assets.validate_references(**body)
        for qid, spec in specs:
            checkpoint()
            if len(spec.labels) == 1:
                jobs.append((qid, spec, None))
                continue

            def admit(prompt_tokens):
                if total_tokens + prompt_tokens > MAX_SYSTEMONE_TOTAL_TOKENS:
                    raise RequestValidationError(
                        [
                            field_error(
                                ["questions", qid],
                                "total prepared question tokens exceed "
                                f"{MAX_SYSTEMONE_TOTAL_TOKENS}",
                            )
                        ]
                    )

            if spec.kind == "box":
                from ..systemone_box import prepare_box

                if assets is None:
                    raise APIError(400, "a box question requires an image")
                job = prepare_box(
                    app,
                    body,
                    state,
                    spec.instructions,
                    assets,
                    deadline=deadline,
                    without_slot=without_slot,
                )
                admit(len(job.prompt_tokens))
            else:
                slots = slot_labels(app.tokenizer)
                if len(spec.labels) > len(slots):
                    raise RequestValidationError(
                        [
                            field_error(
                                ["questions", qid, "criteria"],
                                f"the served tokenizer supports "
                                f"{len(slots)} answer slots; "
                                f"{len(spec.labels)} were requested",
                            )
                        ]
                    )
                labels = slots[: len(spec.labels)]
                messages = systemone_messages(
                    state,
                    spec,
                    labels,
                    assets=assets,
                    criteria=body["questions"][qid].get("criteria"),
                )
                job = _question_job(
                    app,
                    messages,
                    labels,
                    deadline,
                    priority,
                    cache_salt,
                    checkpoint,
                    admit,
                )
            total_tokens += len(job.prompt_tokens)
            if assets is not None:
                _keep_image_prefix(job, assets.state_images)
            jobs.append((qid, spec, job))
    if assets is not None and retain is not None:
        retain(
            assets.source_bytes,
            [job.pixel_provider for _, _, job in jobs if job and job.pixel_provider],
        )
    return jobs
