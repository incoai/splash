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

"""Finite-option scoring for Splash's /v1/judgments and TypeSafe's /v1/systemone, both with SemIf's direct-options-v1
prompt. Answers are read from the raw logits of single-token slots; question and row ids never enter the prompt."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import secrets
import string
import threading
import time
import weakref
from array import array
from dataclasses import dataclass

from .. import request_fields
from ..chat_templates import render_chat_template, template_options
from ..errors import (
    APIError,
    ContextLengthError,
    ErrorDialect,
    RequestValidationError,
    field_error,
    remaining_request_time,
)
from ..protocol import MAX_SCORE_TOKENS, AdapterCommandKind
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


def concentration(probabilities):
    """1 minus the normalized entropy, in [0, 1]: how spread the distribution is, not a calibrated confidence."""
    if len(probabilities) < 2:
        return 1.0
    entropy = -sum(p * math.log(p) for p in probabilities if p > 0.0)
    return max(0.0, 1.0 - entropy / math.log(len(probabilities)))


_slot_labels = weakref.WeakKeyDictionary()
_slot_labels_lock = threading.Lock()


def slot_labels(tokenizer):
    """Single-token answer slots sorted by (length, label); every use still checks the prompt."""
    with _slot_labels_lock:
        cached = _slot_labels.get(tokenizer)
    if cached is not None:
        return cached
    labels = []
    for length in (1, 2, 3):
        for letters in itertools.product(string.ascii_uppercase, repeat=length):
            label = "".join(letters)
            encoded = tokenizer.encode(label, add_special_tokens=False)
            if len(encoded) == 1 and tokenizer.decode(encoded) == label:
                labels.append(label)
                if len(labels) >= MAX_SCORE_TOKENS:
                    break
        if len(labels) >= MAX_SCORE_TOKENS:
            break
    result = tuple(labels)
    with _slot_labels_lock:
        _slot_labels[tokenizer] = result
    return result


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
    rendered, _ = render_chat_template(
        tokenizer,
        prompt_tokenizer.quote(messages),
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


_QUESTION_TYPES = {"noul", "choice", "score"}
_QUESTION_FIELDS = {"type", "instructions", "criteria"}
# temperature has no effect, as nothing is sampled, but clients send it.
_SYSTEMONE_FIELDS = {
    "model",
    "state",
    "questions",
    "timeout",
    "priority",
    "cache_salt",
    "lora_adapter",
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


def _question_spec(qid, question):
    """Returns (spec, error details)."""
    loc = ["questions", qid]
    if not isinstance(question, dict):
        return None, [field_error(loc, "question must be an object", "model_type")]
    # As at the top level, a field set to null is one left out.
    question = {key: value for key, value in question.items() if value is not None}
    details = _unsupported_fields(loc, question, _QUESTION_FIELDS)

    def refuse(field, message):
        details.append(field_error([*loc, field], message))

    kind = question.get("type")
    if not isinstance(kind, str) or kind not in _QUESTION_TYPES:
        refuse("type", "type must be noul, choice, or score")
        return None, details
    instructions = question.get("instructions")
    if not _json_description(instructions):
        refuse("instructions", "instructions must be a string, object, or array")
    criteria = question.get("criteria")
    labels = descriptions = None
    if kind == "noul":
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
        elif len(criteria) > MAX_SCORE_TOKENS:
            refuse("criteria", f"score supports at most {MAX_SCORE_TOKENS} levels")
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
    details = _unsupported_fields([], body, _SYSTEMONE_FIELDS)
    state = body.get("state")
    if state is None:
        details.append(field_error(["state"], "field required", "missing"))
    elif not isinstance(state, (str, dict, list)):
        details.append(
            field_error(["state"], "state must be a string, object, or array")
        )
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


def systemone_messages(state, spec, slots):
    """Structured instructions and descriptions stay JSON values in the payload."""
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
        "confidence": concentration(probabilities),
    }


# TypeSafe's SDK reads a fresh request id in this header.
REQUEST_ID_HEADER = "x-typesafe-request-id"


class SystemOneErrors(ErrorDialect):
    """Answers as the FastAPI service it stands in for: 422 with details, 529 for an overload, else as OpenAI does."""

    def answer(self, error):
        if isinstance(error, RequestValidationError):
            return 422, "unprocessable_entity", {"detail": error.details}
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


def post_systemone(exchange, body, deadline):
    answers = {}
    input_tokens = 0
    entries = prepare_systemone(
        exchange.app,
        body,
        deadline=deadline,
        disconnected=exchange.client_disconnected,
    )
    jobs = [job for _, _, job in entries if job is not None]
    lease = 0
    generation = None
    try:
        if (
            not getattr(exchange, "_adapter_lease", 0)
            and len(jobs) > 1
            and jobs[0].adapter not in ("", "base")
        ):
            # Choose the handle before sending Pin, so even a timed-out Pin
            # can be followed by Release on the same ordered connection.
            lease = secrets.randbits(64) or 1
            generation = exchange.app.backend.runtime.restart_count + 1
            remaining = remaining_request_time(deadline)
            expiry = (
                min(0xFFFFFFFFFFFFFFFF, int((time.time() + remaining) * 1_000_000))
                if math.isfinite(remaining)
                else 0xFFFFFFFFFFFFFFFF
            )
            result = exchange.app.backend.adapter_command(
                AdapterCommandKind.PIN,
                jobs[0].adapter,
                timeout=min(30.0, remaining),
                lease=lease,
                expiry_unix_micros=expiry,
                generation=generation,
                request_deadline=deadline,
            )
            if "error" in result:
                lease = 0
                raise APIError(400, str(result["error"]))
            for job in jobs:
                job.adapter = ""
                job.adapter_lease = lease
        for qid, spec, job in entries:
            if job is None:
                answers[qid] = systemone_answer(spec, [1.0])
                continue
            # One admitted job per HTTP request preserves the existing
            # queue bound and lets later questions reuse the state prefix.
            exchange.submit(job)
            result = await_done(exchange, job)
            input_tokens += result.prompt_tokens
            answers[qid] = systemone_answer(spec, softmax(list(result.option_logits)))
    finally:
        if lease:
            try:
                exchange.app.backend.adapter_command(
                    AdapterCommandKind.RELEASE,
                    timeout=5.0,
                    lease=lease,
                    generation=generation,
                )
            except (APIError, ConnectionResetError):
                # The generation may already have ended.
                pass
    exchange.send_json(
        200,
        {
            "model": exchange.app.response_model,
            "answers": answers,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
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
    app, messages, labels, checkpoint, what, admit=lambda prompt_tokens: None
):
    """Encodes a prompt within the context; a render failure is the request's error, as its input drives the template."""

    def fits(prompt_tokens):
        checkpoint()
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
            "lora_adapter",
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
    adapter = request_fields.lora_adapter(body)
    checkpoint = _preparation_checkpoint(deadline, disconnected)
    labels = LETTERS[: len(body["options"])]
    with app.preparation(deadline):
        tokens, slots, prompt = _encode_score_prompt(
            app, judgment_messages(body), labels, checkpoint, "judgment"
        )
        checkpoint()
        job = app.score_job(tokens, slots, deadline, priority, cache_salt, adapter)
    return job, digest(prompt)


def prepare_systemone(app, body, *, deadline, disconnected):
    """Returns (question id, spec, job) for each question; the job is None where the spec alone answers."""
    details = []
    model = body.get("model")
    if not isinstance(model, str) or not model:
        details.append(field_error(["model"], "field required", "missing"))
    elif not app.accepts_model(model):
        details.append(
            field_error(["model"], f"model {model} is not served by this endpoint")
        )
    state, specs, question_details = validate_systemone(body)
    details.extend(question_details)
    try:
        priority = request_fields.priority(body)
    except APIError as error:
        details.append(field_error(["priority"], error.message))
    try:
        cache_salt = request_fields.cache_salt(body)
    except APIError as error:
        details.append(field_error(["cache_salt"], error.message))
    try:
        adapter = request_fields.lora_adapter(body)
    except APIError as error:
        details.append(field_error(["lora_adapter"], error.message))
    if details:
        raise RequestValidationError(details)
    jobs = []
    total_tokens = 0
    checkpoint = _preparation_checkpoint(deadline, disconnected)
    with app.preparation(deadline):
        for qid, spec in specs:
            if len(spec.labels) == 1:
                jobs.append((qid, spec, None))
                continue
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

            messages = systemone_messages(state, spec, labels)
            tokens, slot_ids, _ = _encode_score_prompt(
                app, messages, labels, checkpoint, "question", admit
            )
            total_tokens += len(tokens)
            jobs.append(
                (
                    qid,
                    spec,
                    app.score_job(
                        tokens, slot_ids, deadline, priority, cache_salt, adapter
                    ),
                )
            )
    return jobs
