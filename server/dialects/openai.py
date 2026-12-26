"""OpenAI's Chat and text completions: their routes, answers and builders."""

from functools import partial

from .. import request_fields
from ..errors import APIError, oldest_image_named
from ..metrics import timings_dict, usage_dict


def post_chat(exchange, body, deadline):
    with oldest_image_named(_image_paths(body)):
        return _post(exchange, body, deadline, exchange.app.prepare, chat=True)


def post_completion(exchange, body, deadline):
    return _post(exchange, body, deadline, exchange.app.prepare_completion, chat=False)


def post_chat_count_tokens(exchange, body, deadline):
    with oldest_image_named(_image_paths(body)):
        tokens = exchange.app.count_tokens(body, deadline=deadline)
    exchange.send_json(200, {"input_tokens": tokens})


def _post(exchange, body, deadline, prepare, *, chat):
    """Prepare a completion and the answer that writes its output."""
    streamed, flags = request_fields.generation(body)
    include_usage = _include_usage(body)
    job = prepare(body, deadline=deadline, flags=flags)
    if streamed:
        return job, partial(stream, exchange, include_usage=include_usage, chat=chat)
    return job, partial(complete, exchange, chat=chat)


def _image_paths(body):
    """Chat paths refer to the original message and content indices."""
    for i, message in enumerate(body["messages"]):
        content = message.get("content")
        if isinstance(content, list):
            for j, part in enumerate(content):
                kind = part.get("type")
                if kind in ("image_url", "input_image"):
                    yield f"messages[{i}].content[{j}].{kind}"


def _include_usage(body):
    options = body.get("stream_options", {})
    if isinstance(options, dict):
        include_usage = options.get("include_usage")
        if include_usage is None or isinstance(include_usage, bool):
            return bool(include_usage)
    raise APIError(400, "invalid streaming options")


def complete(exchange, job, *, chat):
    collected = exchange.collect(job)
    model = exchange.app.response_model
    if not chat:
        exchange.send_json(
            200,
            text_completion_response(model, job, collected.result, collected.content),
        )
        return
    message = {"role": "assistant", "content": collected.content or None}
    if collected.reasoning:
        message["reasoning_content"] = collected.reasoning
    if collected.tool_calls:
        message["tool_calls"] = collected.tool_calls
    exchange.send_json(
        200,
        completion_response(model, job, collected.result, message, collected.called),
    )


def stream(exchange, job, include_usage, *, chat):
    chunk = partial(
        stream_chunk if chat else text_completion_chunk,
        exchange.app.response_model,
        job.public_id,
        job.created_at,
    )
    empty = {} if chat else ""
    started = False

    def payload(field, text):
        return {field: text} if chat else text

    def start():
        nonlocal started
        started = True
        exchange.start_event_stream()
        if chat:
            exchange.sse(chunk({"role": "assistant", "content": ""}))

    def keepalive():
        # A chunk that adds nothing, as clients that time out on missing data events ignore SSE
        # comments.
        if started:
            exchange.sse(chunk(empty))
        else:
            exchange.sse_keepalive()

    def run():
        collected = exchange.collect(
            job,
            on_start=start,
            streaming=True,
            on_text=lambda field, text: exchange.sse(chunk(payload(field, text))),
            on_tool_delta=lambda delta: exchange.sse(chunk({"tool_calls": [delta]})),
            on_idle=keepalive,
            on_progress=lambda progress: exchange.sse(
                chunk(empty) | {"prompt_progress": progress}
            ),
        )
        result = collected.result
        exchange.sse(
            chunk(
                empty,
                finish_reason(result, collected.called),
                timings=timings_dict(result),
            )
        )
        if include_usage:
            exchange.sse(
                chunk(empty, usage=usage_dict(result, job), metrics=result.metrics)
            )
        exchange.sse("[DONE]")

    def send_error(error):
        exchange.sse(exchange.errors.payload(error))
        exchange.sse("[DONE]")

    exchange.guarded_stream(job, run, send_error)


def finish_reason(result, called):
    """OpenAI's finish_reason; `called` is whether the output's tool calls count as made."""
    if called:
        return "tool_calls"
    return result.reason


def _response(model, job, result, id_prefix, object_type, choice):
    return {
        "id": f"{id_prefix}-{job.public_id}",
        "object": object_type,
        "created": job.created_at,
        "model": model,
        "choices": [{"index": 0, **choice}],
        "usage": usage_dict(result, job),
        "metrics": result.metrics,
        "timings": timings_dict(result),
    }


def completion_response(model, job, result, message, called):
    choice = {"message": message, "finish_reason": finish_reason(result, called)}
    return _response(model, job, result, "chatcmpl", "chat.completion", choice)


def text_completion_response(model, job, result, text):
    choice = {"text": text, "logprobs": None, "finish_reason": result.reason}
    return _response(model, job, result, "cmpl", "text_completion", choice)


def _chunk(chunk_id, object_type, created, model, choice, **rest):
    """`rest` is the chunk's usage, metrics and timings; one with the usage has no choice."""
    return {
        "id": chunk_id,
        "object": object_type,
        "created": created,
        "model": model,
        "choices": [] if "usage" in rest else [{"index": 0, **choice}],
        **rest,
    }


def stream_chunk(model, request_id, created, delta, finish_reason=None, **rest):
    chunk_id, object_type = f"chatcmpl-{request_id}", "chat.completion.chunk"
    choice = {"delta": delta, "finish_reason": finish_reason}
    return _chunk(chunk_id, object_type, created, model, choice, **rest)


def text_completion_chunk(model, request_id, created, text, finish_reason=None, **rest):
    chunk_id, object_type = f"cmpl-{request_id}", "text_completion"
    choice = {"text": text, "logprobs": None, "finish_reason": finish_reason}
    return _chunk(chunk_id, object_type, created, model, choice, **rest)
