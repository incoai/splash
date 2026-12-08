"""OpenAI's Chat and text completions: their routes, answers and builders.
A completion answers whole, or as chunks in server-sent events. Text
completions have no tools."""

from functools import partial

from .. import request_fields, web_search
from ..errors import APIError, oldest_image_named
from ..metrics import timings_dict, usage_dict


def post_chat(exchange, body, deadline):
    with oldest_image_named(_image_paths(body)):
        return _post(exchange, body, deadline, exchange.app.prepare, chat=True)


def post_completion(exchange, body, deadline):
    return _post(exchange, body, deadline, exchange.app.prepare_completion, chat=False)


def post_chat_count_tokens(exchange, body, deadline):
    # The count answers what a generation of this body would send, the
    # built-in search tool included where a generation would run it.
    _web_search(body, exchange, chat=True)
    with oldest_image_named(_image_paths(body)):
        tokens = exchange.app.count_tokens(body, deadline=deadline)
    exchange.send_json(200, {"input_tokens": tokens})


def _post(exchange, body, deadline, prepare, *, chat):
    """Prepare a Chat or text completion, and the answer that writes its
    output: whole, or as a stream."""
    streamed, flags = request_fields.generation(body)
    stream_options = _stream_options(body)
    search, engines = _web_search(body, exchange, chat=chat)
    job = prepare(body, deadline=deadline, flags=flags)
    if streamed:
        return job, partial(
            stream,
            exchange,
            stream_options=stream_options,
            chat=chat,
            search=search,
            engines=engines,
            body=body,
            deadline=deadline,
            flags=flags,
        )
    return job, partial(
        complete,
        exchange,
        chat=chat,
        search=search,
        engines=engines,
        body=body,
        deadline=deadline,
        flags=flags,
    )


def _web_search(body, exchange, *, chat):
    """The built-in search of a Chat request and its engines: the request's
    own web_search and web_search_engine over the server's defaults. The
    effective values ride in the body, where _prepare_prompt injects the
    tool against them, so the loop and the prompt can never disagree. Text
    completions have no tools, and the other APIs build their own bodies,
    which never carry the fields."""
    if not chat:
        return False, ()
    search = web_search.request_enabled(body, exchange.app.web_search)
    engine = web_search.request_engine(body, exchange.app.web_search_engine)
    body["web_search"] = search
    body["web_search_engine"] = engine
    return search, web_search.resolve_engines(engine) if search else ()


def _message_tools(body):
    """Whether a message of the request declares tools of its own."""
    return any(
        isinstance(message, dict) and message.get("tools")
        for message in body.get("messages") or ()
    )


def _image_paths(body):
    """Chat paths refer to the original message and content indices."""
    for i, message in enumerate(body["messages"]):
        content = message.get("content")
        if isinstance(content, list):
            for j, part in enumerate(content):
                kind = part.get("type")
                if kind in ("image_url", "input_image"):
                    yield f"messages[{i}].content[{j}].{kind}"


def _stream_options(body):
    """A Chat or text completion request's stream_options."""
    options = body.get("stream_options", {})
    if not isinstance(options, dict):
        raise APIError(400, "invalid streaming options")
    # A null include_usage is one left out, as a null field is.
    include_usage = options.get("include_usage")
    if include_usage is None:
        include_usage = False
    if not isinstance(include_usage, bool):
        raise APIError(400, "invalid streaming options")
    return {"include_usage": include_usage}


def complete(exchange, job, *, chat, search=False, engines=(), body=None,
             deadline=None, flags=None):
    if chat and search:
        # The server runs the built-in tool's searches itself, between
        # generations of the one request; the answer is the last round's.
        collected, final = web_search.run_rounds(
            exchange,
            body,
            deadline=deadline,
            flags=flags,
            job=job,
            engines=engines,
            collect=lambda j, *, first: exchange.collect(j),
        )
    else:
        collected, final = exchange.collect(job), job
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
        completion_response(
            model, job, collected.result, message, collected.called, usage_job=final
        ),
    )


def stream(exchange, job, stream_options, *, chat, search=False, engines=(),
           body=None, deadline=None, flags=None):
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
        # After the start, a chunk that adds nothing: tool arguments of
        # arrays and objects are buffered until complete, which can take
        # minutes, and clients that time out on missing data events ignore
        # SSE comments.
        if started:
            exchange.sse(chunk(empty))
        else:
            exchange.sse_keepalive()

    # A round of the search loop belongs to the server: where the request
    # declares no tools of its own, its built-in tool's calls are the only
    # ones and the server runs them, so their deltas are held back — two
    # rounds' index-0 calls would merge in a client that reads them. Where
    # the client declares tools, a round's calls are its own to read.
    holds_own_tools = bool(body) and bool(body.get("tools") or _message_tools(body))
    suppress_tool_deltas = search and not holds_own_tools

    def on_tool_delta(delta):
        if not suppress_tool_deltas:
            exchange.sse(chunk({"tool_calls": [delta]}))

    def on_search(status):
        exchange.sse(chunk(empty) | {"web_search": status})

    def collect_round(round_job, *, first):
        return exchange.collect(
            round_job,
            # Only the first round opens the stream: its role chunk is the
            # one the request starts with, and later rounds continue it.
            on_start=start if first else None,
            streaming=True,
            on_text=lambda field, text: exchange.sse(chunk(payload(field, text))),
            on_tool_delta=on_tool_delta,
            on_idle=keepalive,
            on_progress=lambda progress: exchange.sse(
                chunk(empty) | {"prompt_progress": progress}
            ),
        )

    def run():
        if chat and search:
            collected, final = web_search.run_rounds(
                exchange,
                body,
                deadline=deadline,
                flags=flags,
                job=job,
                engines=engines,
                collect=collect_round,
                on_search=on_search,
            )
        else:
            collected, final = collect_round(job, first=True), job
        result = collected.result
        exchange.sse(
            chunk(
                empty,
                finish_reason(result, collected.called),
                timings=timings_dict(result),
            )
        )
        if stream_options.get("include_usage"):
            exchange.sse(
                chunk(empty, usage=usage_dict(result, final), metrics=result.metrics)
            )
        exchange.sse("[DONE]")

    def send_error(error):
        exchange.sse(exchange.errors.payload(error))
        exchange.sse("[DONE]")

    exchange.guarded_stream(job, run, send_error)


def finish_reason(result, called):
    """OpenAI finish_reason: tool_calls when the output's tool calls count as
    made (Collected.called)."""
    if called:
        return "tool_calls"
    return result.reason


def completion_response(model, job, result, message, called, usage_job=None):
    # A search loop answers from its last round while the response keeps the
    # first job's id and creation time; usage_job names whose reasoning the
    # usage counts.
    return {
        "id": f"chatcmpl-{job.public_id}",
        "object": "chat.completion",
        "created": job.created_at,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason(result, called),
            }
        ],
        "usage": usage_dict(result, usage_job if usage_job is not None else job),
        "metrics": result.metrics,
        "timings": timings_dict(result),
    }


def text_completion_response(model, job, result, text):
    return {
        "id": f"cmpl-{job.public_id}",
        "object": "text_completion",
        "created": job.created_at,
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": None,
                "finish_reason": result.reason,
            }
        ],
        "usage": usage_dict(result, job),
        "metrics": result.metrics,
        "timings": timings_dict(result),
    }


def _chunk(object_type, chunk_id, created, model, choice, usage, metrics, timings):
    chunk = {
        "id": chunk_id,
        "object": object_type,
        "created": created,
        "model": model,
        "choices": [choice],
    }
    if usage is not None:
        chunk["choices"] = []
        chunk["usage"] = usage
    if metrics is not None:
        chunk["metrics"] = metrics
    if timings is not None:
        chunk["timings"] = timings
    return chunk


def stream_chunk(
    model,
    request_id,
    created,
    delta,
    finish_reason=None,
    usage=None,
    metrics=None,
    timings=None,
):
    return _chunk(
        "chat.completion.chunk",
        f"chatcmpl-{request_id}",
        created,
        model,
        {"index": 0, "delta": delta, "finish_reason": finish_reason},
        usage,
        metrics,
        timings,
    )


def text_completion_chunk(
    model,
    request_id,
    created,
    text,
    finish_reason=None,
    usage=None,
    metrics=None,
    timings=None,
):
    return _chunk(
        "text_completion",
        f"cmpl-{request_id}",
        created,
        model,
        {"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason},
        usage,
        metrics,
        timings,
    )
