"""OpenAI's Chat and text completions: their routes, answers and builders.
A completion answers whole, or as chunks in server-sent events. Text
completions have no tools."""

import codecs
from functools import partial

from .. import request_fields
from ..errors import APIError, oldest_image_named
from ..metrics import timings_dict, usage_dict
from ..tokenization import token_piece_bytes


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
    """Prepare a Chat or text completion, and the answer that writes its
    output: whole, or as a stream."""
    streamed, flags = request_fields.generation(body)
    stream_options = _stream_options(body)
    job = prepare(body, deadline=deadline, flags=flags)
    if streamed:
        return job, partial(stream, exchange, stream_options=stream_options, chat=chat)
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


def _chat_logprobs(tokenizer, records):
    content = []
    for token_id, lp, _offset in records:
        token_str, token_bytes = token_piece_bytes(tokenizer, token_id)
        top = []
        for alt in lp.top:
            alt_str, alt_bytes = token_piece_bytes(tokenizer, alt.token)
            top.append(
                {
                    "token": alt_str,
                    "logprob": alt.logprob,
                    "bytes": alt_bytes,
                }
            )
        content.append(
            {
                "token": token_str,
                "logprob": lp.logprob,
                "bytes": token_bytes,
                "top_logprobs": top,
            }
        )
    return {"content": content, "refusal": None}


def _text_logprobs(tokenizer, records, include_top, base_offset=0):
    tokens = []
    token_logprobs = []
    top_logprobs = [] if include_top else None
    text_offset = []
    for token_id, lp, offset in records:
        token_str, _ = token_piece_bytes(tokenizer, token_id)
        tokens.append(token_str)
        text_offset.append(offset + base_offset)
        if lp is None:
            token_logprobs.append(None)
            if include_top:
                top_logprobs.append(None)
            continue
        token_logprobs.append(lp.logprob)
        if include_top:
            alts = {}
            for alt in lp.top:
                alt_str, _ = token_piece_bytes(tokenizer, alt.token)
                alts.setdefault(alt_str, alt.logprob)
            if token_str not in alts:
                alts[token_str] = lp.logprob
            top_logprobs.append(alts)
    return {
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    }


def _echo_prompt_records(tokenizer, job, prompt_logprobs_map):
    pieces_and_bytes = [token_piece_bytes(tokenizer, tid) for tid in job.prompt_tokens]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    decoded_parts = []
    records = []
    offset = 0
    for index, (token_id, (piece, raw_bytes)) in enumerate(
        zip(job.prompt_tokens, pieces_and_bytes, strict=True)
    ):
        lp = None if index == 0 else prompt_logprobs_map.get(index)
        records.append((token_id, lp, offset))
        # A BOS token added by encode(add_special_tokens=True) is absent from
        # the raw prompt string; do not advance offset or feed it to the decoder.
        if (
            index == 0
            and job.echo_prompt_text is not None
            and piece
            and not job.echo_prompt_text.startswith(piece)
        ):
            continue
        chunk = decoder.decode(bytes(raw_bytes), final=False)
        decoded_parts.append(chunk)
        offset += len(chunk)
    tail = decoder.decode(b"", final=True)
    if tail:
        decoded_parts.append(tail)
    echo_text = (
        job.echo_prompt_text
        if job.echo_prompt_text is not None
        else "".join(decoded_parts)
    )
    echo_len = len(echo_text)
    if offset > echo_len:
        records = [(tid, lp, min(off, echo_len)) for tid, lp, off in records]
    return echo_text, records, echo_len


def complete(exchange, job, *, chat):
    collected = exchange.collect(job)
    model = exchange.app.response_model
    tokenizer = exchange.app.tokenizer
    if not chat:
        text = collected.content
        if getattr(job, "echo", False):
            echo_text, prompt_records, echo_len = _echo_prompt_records(
                tokenizer, job, collected.prompt_logprobs
            )
            text = echo_text + text
            if job.return_logprobs:
                combined = prompt_records + [
                    (tid, lp, off + echo_len)
                    for tid, lp, off in collected.content_logprobs
                ]
                logprobs = _text_logprobs(tokenizer, combined, job.top_logprobs > 0)
            else:
                logprobs = None
        else:
            logprobs = (
                _text_logprobs(
                    tokenizer, collected.content_logprobs, job.top_logprobs > 0
                )
                if job.return_logprobs
                else None
            )
        exchange.send_json(
            200,
            text_completion_response(
                model, job, collected.result, text, logprobs=logprobs
            ),
        )
        return
    message = {"role": "assistant", "content": collected.content or None}
    if collected.reasoning:
        message["reasoning_content"] = collected.reasoning
    if collected.tool_calls:
        message["tool_calls"] = collected.tool_calls
    logprobs = (
        _chat_logprobs(tokenizer, collected.content_logprobs)
        if job.return_logprobs
        else None
    )
    exchange.send_json(
        200,
        completion_response(
            model, job, collected.result, message, collected.called, logprobs=logprobs
        ),
    )


def stream(exchange, job, stream_options, *, chat):
    chunk = partial(
        stream_chunk if chat else text_completion_chunk,
        exchange.app.response_model,
        job.public_id,
        job.created_at,
    )
    empty = {} if chat else ""
    started = False
    return_logprobs = bool(getattr(job, "return_logprobs", False))
    echo = not chat and bool(getattr(job, "echo", False))
    echo_sent = False
    echo_offset = 0
    prompt_logprobs_map = {}
    tokenizer = getattr(exchange.app, "tokenizer", None)

    def payload(field, text):
        return {field: text} if chat else text

    def flush_echo():
        nonlocal echo_sent, echo_offset
        if not echo or echo_sent:
            return
        echo_sent = True
        echo_text, prompt_records, echo_len = _echo_prompt_records(
            tokenizer, job, prompt_logprobs_map
        )
        echo_offset = echo_len
        logprobs = (
            _text_logprobs(tokenizer, prompt_records, job.top_logprobs > 0)
            if return_logprobs
            else None
        )
        exchange.sse(chunk(echo_text, logprobs=logprobs))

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

    def on_prompt_logprobs(start_pos, lps):
        for offset, lp in enumerate(lps):
            prompt_logprobs_map[start_pos + offset] = lp

    def on_text(field, text):
        flush_echo()
        exchange.sse(chunk(payload(field, text)))

    def on_content_logprobs(text, records):
        if chat:
            logprobs = _chat_logprobs(tokenizer, records) if records else None
            exchange.sse(chunk({"content": text}, logprobs=logprobs))
        else:
            flush_echo()
            logprobs = (
                _text_logprobs(
                    tokenizer,
                    records,
                    job.top_logprobs > 0,
                    base_offset=echo_offset,
                )
                if records
                else None
            )
            exchange.sse(chunk(text, logprobs=logprobs))

    def run():
        collected = exchange.collect(
            job,
            on_start=start,
            streaming=True,
            on_text=on_text,
            on_tool_delta=lambda delta: exchange.sse(chunk({"tool_calls": [delta]})),
            on_idle=keepalive,
            on_progress=lambda progress: exchange.sse(
                chunk(empty) | {"prompt_progress": progress}
            ),
            on_content_logprobs=on_content_logprobs if return_logprobs else None,
            on_prompt_logprobs=on_prompt_logprobs if echo else None,
        )
        flush_echo()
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
                chunk(empty, usage=usage_dict(result, job), metrics=result.metrics)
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


def completion_response(model, job, result, message, called, logprobs=None):
    choice = {
        "index": 0,
        "message": message,
        "finish_reason": finish_reason(result, called),
    }
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return {
        "id": f"chatcmpl-{job.public_id}",
        "object": "chat.completion",
        "created": job.created_at,
        "model": model,
        "choices": [choice],
        "usage": usage_dict(result, job),
        "metrics": result.metrics,
        "timings": timings_dict(result),
    }


def text_completion_response(model, job, result, text, logprobs=None):
    return {
        "id": f"cmpl-{job.public_id}",
        "object": "text_completion",
        "created": job.created_at,
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": text,
                "logprobs": logprobs,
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
    logprobs=None,
):
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    return _chunk(
        "chat.completion.chunk",
        f"chatcmpl-{request_id}",
        created,
        model,
        choice,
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
    logprobs=None,
):
    return _chunk(
        "text_completion",
        f"cmpl-{request_id}",
        created,
        model,
        {
            "index": 0,
            "text": text,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
        },
        usage,
        metrics,
        timings,
    )
