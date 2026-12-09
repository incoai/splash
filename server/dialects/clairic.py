"""Clairic-compatible typed value extraction over Splash scoring & JSON schemas.

Exposes ``POST /v1/clairic`` and ``POST /v1/extract`` matching Cloudflare
Clairic's request/response contract (scalar types, Unicode code-point spans,
list, estimate/forecast CDF quantiles, null_threshold gating, and optional
multimodal images) backed by the resident model via zero-token /v1/systemone
scoring and grammar-constrained strict json_schema generation.
"""

from __future__ import annotations

import json
import math
import re

from ..errors import APIError, RequestValidationError, field_error

_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_SCALAR_TYPES = frozenset({"text", "number", "date", "time", "datetime", "duration"})
_ALL_TYPES = _SCALAR_TYPES | {"list", "estimate", "forecast"}
_LIST_ITEM_TYPES = frozenset({"text", "number", "date"})
_QUANT_BUCKETS = 12
_MISSING = object()

_SYSTEM_PROMPT = (
    "You are a precise structured value extractor. Extract ONLY values "
    "explicitly present in or directly computable from the provided evidence. "
    "For text fields (including list of text), copy exact verbatim "
    "substrings character-for-character from state without paraphrasing or "
    "translating. For number fields, normalize written or formatted numbers "
    "(e.g. '兩千三百元' -> 2300, '$1,250.50' -> 1250.5) to JSON numbers. "
    "For date fields, normalize to ISO YYYY-MM-DD using reference_date if "
    "provided; time to HH:MM or HH:MM:SS; datetime to ISO-8601. Return null "
    "for any field not supported by the evidence."
)

_IMAGE_SYSTEM_PROMPT = (
    "You are a precise structured value extractor for images and text. "
    "Examine BOTH the attached image(s) AND any text in state. Visual values "
    "such as colors, labels, text, numbers, dates, or objects visible in the "
    "image(s) DO NOT need to appear in state. "
    "For each field output an object with: "
    "(1) present (boolean): true if determinable from image(s) or state, false otherwise; "
    "(2) value: the normalized extracted value matching the field type, or null if present is false; "
    "(3) present_probability (number in 0.0..1.0): probability the field IS actually present "
    "(e.g. ~0.95 when clearly visible in the image/text, ~0.05 when clearly absent); "
    "(4) guess: best-effort candidate value matching the field type (never diagnostic words "
    "or confidence labels), or null if no reasonable guess exists. "
    "When a text field comes from state text, copy an exact verbatim substring."
)


def _field_desc(spec):
    for key in ("instructions", "description"):
        val = spec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _is_finite(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_request(app, body):
    """Validate Clairic payload before inference; raises 404 on unknown model
    or RequestValidationError (422) on schema violations."""
    details = []
    model = body.get("model")
    if model is not None and not isinstance(model, str):
        details.append(field_error(["model"], "model must be a string"))
    elif (
        isinstance(model, str)
        and model
        and model != "clairic"
        and not app.accepts_model(model)
    ):
        raise APIError(404, f"model {model} not found", "model_not_found")

    images = body.get("images")
    if images is not None:
        if not isinstance(images, list) or any(
            not isinstance(item, str) or not item for item in images
        ):
            details.append(
                field_error(["images"], "images must be a list of data URL strings")
            )
        elif len(images) > 4:
            details.append(field_error(["images"], "at most 4 images are allowed"))

    state = body.get("state", "" if images else _MISSING)
    if state is _MISSING:
        details.append(field_error(["state"], "field required", "missing"))
    elif not isinstance(state, str):
        details.append(field_error(["state"], "state must be a string"))
    elif not state and not images:
        details.append(
            field_error(["state"], "state must be non-empty when images are absent")
        )

    reference_date = body.get("reference_date")
    if reference_date is not None and not isinstance(reference_date, str):
        details.append(
            field_error(["reference_date"], "reference_date must be a string")
        )

    options = body.get("options")
    if options is not None and not isinstance(options, dict):
        details.append(field_error(["options"], "options must be an object"))

    fields = body.get("fields", _MISSING)
    parsed_fields = []
    if fields is _MISSING:
        details.append(field_error(["fields"], "field required", "missing"))
    elif not isinstance(fields, dict) or not fields:
        details.append(field_error(["fields"], "fields must be a nonempty object"))
    else:
        for name, spec in fields.items():
            loc = ["fields", str(name)]
            if not isinstance(name, str) or not _FIELD_NAME_RE.fullmatch(name):
                details.append(
                    field_error(
                        loc, "field name must match ^[A-Za-z_][A-Za-z0-9_.-]{0,63}$"
                    )
                )
                continue
            if not isinstance(spec, dict):
                details.append(field_error(loc, "field spec must be an object"))
                continue
            for key in ("instructions", "description"):
                if (
                    key in spec
                    and spec[key] is not None
                    and not isinstance(spec[key], str)
                ):
                    details.append(field_error([*loc, key], f"{key} must be a string"))
            ftype = spec.get("type")
            if not isinstance(ftype, str) or ftype not in _ALL_TYPES:
                details.append(
                    field_error(
                        [*loc, "type"],
                        f"type must be one of {sorted(_ALL_TYPES)}",
                    )
                )
                continue
            threshold = spec.get("null_threshold", 0.5)
            if not _is_finite(threshold) or not 0.0 <= float(threshold) <= 1.0:
                details.append(
                    field_error(
                        [*loc, "null_threshold"],
                        "null_threshold must be a number in [0, 1]",
                    )
                )
            if ftype == "list":
                items = spec.get("items", "text")
                if not isinstance(items, str) or items not in _LIST_ITEM_TYPES:
                    details.append(
                        field_error(
                            [*loc, "items"],
                            "list items must be text, number, or date",
                        )
                    )
            if ftype in ("estimate", "forecast"):
                lo = spec.get("min")
                hi = spec.get("max")
                if not _is_finite(lo) or not _is_finite(hi) or float(lo) >= float(hi):
                    details.append(
                        field_error(
                            loc,
                            f"{ftype} requires finite min < max bounds",
                        )
                    )
                scale = spec.get("scale", "linear")
                if scale not in ("linear", "log"):
                    details.append(
                        field_error([*loc, "scale"], "scale must be linear or log")
                    )
                elif scale == "log" and _is_finite(lo) and float(lo) <= 0.0:
                    details.append(
                        field_error([*loc, "min"], "log scale requires min > 0")
                    )
                if ftype == "forecast":
                    horizon = spec.get("horizon", 1)
                    if (
                        isinstance(horizon, bool)
                        or not isinstance(horizon, int)
                        or not 1 <= horizon <= 64
                    ):
                        details.append(
                            field_error(
                                [*loc, "horizon"],
                                "forecast horizon must be an integer in [1, 64]",
                            )
                        )
            parsed_fields.append((name, spec))

    if details:
        raise RequestValidationError(details)
    if images and not app.vision:
        raise APIError(400, "images are not supported by this model")
    return state, parsed_fields, images or [], reference_date, options or {}


def _scalar_json_schema(spec):
    ftype = spec["type"]
    if ftype == "number":
        if spec.get("integer") is True or spec.get("decimals") == 0:
            return {"type": ["integer", "null"]}
        return {"type": ["number", "null"]}
    return {"type": ["string", "null"]}


def _field_json_schema(spec):
    ftype = spec["type"]
    if ftype == "list":
        item_type = spec.get("items", "text")
        item_schema = (
            {"type": "number"} if item_type == "number" else {"type": "string"}
        )
        return {"type": "array", "items": item_schema}
    return _scalar_json_schema(spec)


def _find_all_occurrences(haystack, needle):
    if not haystack or not needle:
        return []
    spans = []
    start = 0
    step = len(needle)
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        spans.append((idx, idx + step))
        start = idx + step
    if spans:
        return spans
    # Fallback: whitespace-tolerant or case-insensitive match preserving exact state slice.
    parts = [re.escape(part) for part in needle.split()]
    if parts:
        pat = r"\s+".join(parts)
        for flags in (0, re.IGNORECASE):
            found = [m.span() for m in re.finditer(pat, haystack, flags)]
            if found:
                return found
    return []


def _snippet(state, lo, hi, window=48):
    left = max(0, lo - window)
    right = min(len(state), hi + window)
    prefix = "..." if left > 0 else ""
    suffix = "..." if right < len(state) else ""
    return f"{prefix}{state[left:lo]}>>>{state[lo:hi]}<<<{state[hi:right]}{suffix}"


def _disambiguate_span(
    exchange, state, name, instructions, spans, deadline, extra, *, run_systemone
):
    if not spans:
        return None, 0, 0
    if len(spans) == 1:
        return spans[0], 0, 0
    chosen = spans[:16]
    criteria = {
        str(idx): _snippet(state, lo, hi) for idx, (lo, hi) in enumerate(chosen)
    }
    desc = instructions or f"value for {name}"
    sys1_body = {
        "model": exchange.app.response_model,
        "state": state,
        "debias": "reverse",
        "questions": {
            "pick": {
                "type": "choice",
                "instructions": (
                    f"Which highlighted occurrence best matches field '{name}' ({desc})?"
                ),
                "criteria": criteria,
            }
        },
        **extra,
    }
    res = run_systemone(exchange, sys1_body, deadline)
    idx = int(res["answers"]["pick"]["choice"])
    return chosen[idx], res["usage"]["input_tokens"], 1


def _normalize_number(value, spec):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        cleaned = re.sub(r"[,$€£¥\s]", "", value.strip())
        try:
            num = float(cleaned)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(num):
        return None
    if spec.get("integer") is True or spec.get("decimals") == 0:
        return int(round(num))
    if isinstance(spec.get("decimals"), int) and spec["decimals"] > 0:
        return round(num, spec["decimals"])
    if num.is_integer():
        return int(num)
    return num


def _bucket_edges(lo, hi, scale, count=_QUANT_BUCKETS):
    lo_f, hi_f = float(lo), float(hi)
    if scale == "log":
        a, b = math.log(lo_f), math.log(hi_f)
        return [math.exp(a + (b - a) * i / count) for i in range(count + 1)]
    return [lo_f + (hi_f - lo_f) * i / count for i in range(count + 1)]


def _cdf_quantile(edges, probs, scale, target_q):
    p_below = probs[0]
    p_above = probs[-1]
    if target_q <= p_below:
        return edges[0]
    if target_q >= 1.0 - p_above:
        return edges[-1]
    cdf = p_below
    for i in range(len(edges) - 1):
        p = probs[i + 1]
        if cdf + p >= target_q and p > 0:
            frac = (target_q - cdf) / p
            a, b = edges[i], edges[i + 1]
            if scale == "log":
                return math.exp(math.log(a) + frac * (math.log(b) - math.log(a)))
            return a + frac * (b - a)
        cdf += p
    return edges[-1]


def _fmt_bound(val):
    if abs(val) >= 100 or float(val).is_integer():
        return f"{val:.4g}" if not float(val).is_integer() else str(int(val))
    return f"{val:.4g}"


def _run_chat_json(
    exchange, messages, schema, max_tokens, deadline, *, priority, cache_salt
):
    body = {
        "model": exchange.app.response_model,
        "messages": messages,
        "reasoning_effort": "none",
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "clairic_extract",
                "strict": True,
                "schema": schema,
            },
        },
        **({"priority": priority} if priority is not None else {}),
        **({"cache_salt": cache_salt} if cache_salt is not None else {}),
    }
    job = exchange.app.prepare(body, deadline=deadline)
    exchange.submit(job)
    collected = exchange.collect(job)
    parsed = json.loads(collected.content)
    return (
        parsed,
        collected.result.prompt_tokens,
        collected.result.completion_tokens,
    )


def _extract_images_mode(
    exchange, state, parsed_fields, images, reference_date, deadline, extra
):
    """Multimodal Clairic path (Splash scoring does not accept images)."""
    props = {}
    req = []
    field_hints = []
    for name, spec in parsed_fields:
        ftype = spec["type"]
        req.append(name)
        desc = _field_desc(spec)
        field_hints.append(
            {
                "field": name,
                "type": ftype,
                **({"items": spec.get("items", "text")} if ftype == "list" else {}),
                **({"instructions": desc} if desc else {}),
            }
        )
        if ftype in ("estimate", "forecast"):
            props[name] = {
                "type": "object",
                "properties": {
                    "median": {"type": "number"},
                    "p10": {"type": "number"},
                    "p90": {"type": "number"},
                    "p_below": {"type": "number"},
                    "p_above": {"type": "number"},
                    "confidence": {"type": "number"},
                },
                "required": [
                    "median",
                    "p10",
                    "p90",
                    "p_below",
                    "p_above",
                    "confidence",
                ],
                "additionalProperties": False,
            }
        else:
            props[name] = {
                "type": "object",
                "properties": {
                    "present": {"type": "boolean"},
                    "value": _field_json_schema(spec),
                    "present_probability": {"type": "number"},
                    "guess": _field_json_schema(spec),
                },
                "required": ["present", "value", "present_probability", "guess"],
                "additionalProperties": False,
            }

    schema = {
        "type": "object",
        "properties": props,
        "required": req,
        "additionalProperties": False,
    }
    user_parts = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    user_payload = {
        **({"state": state} if state else {}),
        **({"reference_date": reference_date} if reference_date else {}),
        "fields": field_hints,
    }
    user_parts.append(
        {"type": "text", "text": json.dumps(user_payload, ensure_ascii=False)}
    )
    messages = [
        {"role": "system", "content": _IMAGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_parts},
    ]
    extracted, in_tok, out_tok = _run_chat_json(
        exchange,
        messages,
        schema,
        min(4096, max(256, 160 * len(parsed_fields))),
        deadline,
        priority=extra.get("priority"),
        cache_salt=extra.get("cache_salt"),
    )
    answers = {}
    for name, spec in parsed_fields:
        ftype = spec["type"]
        raw = extracted[name]
        if ftype in ("estimate", "forecast"):
            med = float(raw["median"])
            p10 = min(med, float(raw["p10"]))
            p90 = max(med, float(raw["p90"]))
            conf = min(1.0, max(0.0, float(raw["confidence"])))
            p_below = min(1.0, max(0.0, float(raw["p_below"])))
            p_above = min(1.0, max(0.0, float(raw["p_above"])))
            if ftype == "forecast" and spec.get("horizon", 1) > 1:
                h = spec["horizon"]
                answers[name] = {
                    "type": "forecast",
                    "value": [med] * h,
                    "median": [med] * h,
                    "p10": [p10] * h,
                    "p90": [p90] * h,
                    "confidence": conf,
                }
            elif ftype == "forecast":
                answers[name] = {
                    "type": "forecast",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "confidence": conf,
                }
            else:
                answers[name] = {
                    "type": "estimate",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "p_below": p_below,
                    "p_above": p_above,
                    "confidence": conf,
                }
            continue

        p_present = min(1.0, max(0.0, float(raw["present_probability"])))
        p_null = max(0.0, min(1.0, 1.0 - p_present))
        threshold = float(spec.get("null_threshold", 0.5))
        val = raw.get("value")
        guess = raw.get("guess")
        if ftype == "number":
            val = _normalize_number(val, spec)
            guess = _normalize_number(guess, spec)
        if ftype == "list":
            items_out = val if isinstance(val, list) else []
            if spec.get("items", "text") == "number":
                items_out = [
                    n
                    for n in (_normalize_number(x, spec) for x in items_out)
                    if n is not None
                ]
            present = bool(raw.get("present")) and len(items_out) > 0
            if not present and p_null < 0.5:
                p_null = max(p_null, 0.85)
            absent = (not present) or p_null >= threshold
            final_items = [] if absent else items_out
            conf = p_null if absent else max(0.0, min(1.0, 1.0 - p_null))
            ans = {"type": "list", "value": final_items, "confidence": conf}
            if spec.get("items", "text") == "text" and state:
                spans_out = []
                for elem in final_items:
                    found = _find_all_occurrences(state, str(elem))
                    spans_out.append(list(found[0]) if found else None)
                ans["spans"] = spans_out
            answers[name] = ans
            continue

        present = bool(raw.get("present")) and val is not None
        if not present and p_null < 0.5:
            p_null = max(p_null, 0.85)
        absent = (not present) or val is None or p_null >= threshold
        conf = p_null if absent else max(0.0, min(1.0, 1.0 - p_null))
        if guess is None and not absent:
            guess = val
        elif (
            isinstance(guess, str)
            and "confidence" in guess.lower()
            and not (state and guess in state)
        ):
            guess = None if absent else val
        ans = {
            "type": ftype,
            "value": None if absent else val,
            "guess": guess,
            "confidence": conf,
            "p_null": p_null,
        }
        if ftype == "text" and not absent and isinstance(val, str) and state:
            found = _find_all_occurrences(state, val)
            if found:
                lo, hi = found[0]
                ans["value"] = state[lo:hi]
                ans["guess"] = ans["value"]
                ans["span"] = [lo, hi]
        if ftype == "number" and spec.get("unit") and not absent:
            ans["unit"] = spec["unit"]
        answers[name] = ans
    return answers, in_tok, out_tok, 1


def post_clairic(exchange, body, deadline, *, run_systemone):
    state, parsed_fields, images, reference_date, options = _validate_request(
        exchange.app, body
    )
    extra = {key: body[key] for key in ("priority", "cache_salt") if key in body}

    if images:
        answers, in_tok, out_tok, passes = _extract_images_mode(
            exchange, state, parsed_fields, images, reference_date, deadline, extra
        )
        payload = {
            "model": exchange.app.response_model,
            "answers": answers,
            "usage": {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "passes": passes,
            },
        }
        if options.get("return_state_text"):
            payload["state_text"] = state
        exchange.send_json(200, payload)
        return

    value_fields = [
        (name, spec)
        for name, spec in parsed_fields
        if spec["type"] not in ("estimate", "forecast")
    ]
    quant_fields = [
        (name, spec)
        for name, spec in parsed_fields
        if spec["type"] in ("estimate", "forecast")
    ]

    input_tokens = 0
    output_tokens = 0
    passes = 0
    answers = {}

    # 1. Text-only zero-token p_null gate (batched off the shared state prefix).
    p_null_map = {}
    if value_fields:
        pnull_questions = {}
        for name, spec in value_fields:
            desc = _field_desc(spec) or name.replace("_", " ")
            ref_hint = (
                f" (reference date: {reference_date})"
                if reference_date and spec["type"] in ("date", "datetime", "duration")
                else ""
            )
            pnull_questions[f"pnull_{name}"] = {
                "type": "noul",
                "instructions": (
                    f"Does the evidence explicitly specify or provide enough facts "
                    f"to determine field '{name}' ({desc})?{ref_hint}"
                ),
                "criteria": {
                    "true": f"Present — evidence explicitly states or determines '{name}'.",
                    "false": f"Absent — evidence does not provide '{name}'.",
                },
            }
        sys1_pnull = run_systemone(
            exchange,
            {
                "model": exchange.app.response_model,
                "state": state,
                "debias": "reverse",
                "questions": pnull_questions,
                **extra,
            },
            deadline,
        )
        input_tokens += sys1_pnull["usage"]["input_tokens"]
        passes += 1
        for name, _ in value_fields:
            p_present = float(sys1_pnull["answers"][f"pnull_{name}"]["noul"])
            p_null_map[name] = max(0.0, min(1.0, 1.0 - p_present))

    # 2. Grammar-constrained typed extraction in one prefix-reusing pass.
    extracted = {}
    if value_fields:
        props = {}
        req = []
        field_hints = []
        for name, spec in value_fields:
            props[name] = _field_json_schema(spec)
            req.append(name)
            desc = _field_desc(spec)
            hint = {
                "field": name,
                "type": spec["type"],
                **(
                    {"items": spec.get("items", "text")}
                    if spec["type"] == "list"
                    else {}
                ),
                **({"instructions": desc} if desc else {}),
            }
            field_hints.append(hint)
        schema = {
            "type": "object",
            "properties": props,
            "required": req,
            "additionalProperties": False,
        }
        user_payload = {
            "evidence": state,
            **({"reference_date": reference_date} if reference_date else {}),
            "fields": field_hints,
        }
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        extracted, in_t, out_t = _run_chat_json(
            exchange,
            messages,
            schema,
            min(2048, max(256, 96 * len(value_fields))),
            deadline,
            priority=extra.get("priority"),
            cache_salt=extra.get("cache_salt"),
        )
        input_tokens += in_t
        output_tokens += out_t
        passes += 1

    # 3. Resolve exact Unicode spans (with zero-token disambiguation if repeated)
    # and collect candidate answers for verification scoring.
    normalized_candidates = {}
    span_candidates = {}
    for name, spec in value_fields:
        ftype = spec["type"]
        raw = extracted.get(name)
        if ftype == "number":
            normalized_candidates[name] = _normalize_number(raw, spec)
        elif ftype == "list":
            items_in = raw if isinstance(raw, list) else []
            item_type = spec.get("items", "text")
            if item_type == "number":
                norm_list = [
                    n
                    for n in (_normalize_number(x, spec) for x in items_in)
                    if n is not None
                ]
                normalized_candidates[name] = norm_list
            elif item_type == "text":
                fixed_vals = []
                spans_list = []
                used_spans = set()
                for elem in items_in:
                    s_val = "" if elem is None else str(elem)
                    matches = _find_all_occurrences(state, s_val)
                    picked = None
                    for sp in matches:
                        if sp not in used_spans:
                            picked = sp
                            break
                    if picked is not None:
                        used_spans.add(picked)
                        fixed_vals.append(state[picked[0] : picked[1]])
                        spans_list.append([picked[0], picked[1]])
                    else:
                        fixed_vals.append(s_val)
                        spans_list.append(None)
                normalized_candidates[name] = fixed_vals
                span_candidates[name] = spans_list
            else:
                normalized_candidates[name] = [
                    str(x) for x in items_in if x is not None
                ]
        elif ftype == "text" and isinstance(raw, str):
            matches = _find_all_occurrences(state, raw)
            if len(matches) == 1:
                lo, hi = matches[0]
                normalized_candidates[name] = state[lo:hi]
                span_candidates[name] = [lo, hi]
            elif len(matches) > 1:
                picked_span, tok_d, p_d = _disambiguate_span(
                    exchange,
                    state,
                    name,
                    _field_desc(spec),
                    matches,
                    deadline,
                    extra,
                    run_systemone=run_systemone,
                )
                input_tokens += tok_d
                passes += p_d
                lo, hi = picked_span
                normalized_candidates[name] = state[lo:hi]
                span_candidates[name] = [lo, hi]
            else:
                normalized_candidates[name] = raw
        else:
            normalized_candidates[name] = raw

    # 4. Zero-token verification pass for non-null extracted values -> calibrated confidence.
    verify_questions = {}
    for name, spec in value_fields:
        cand = normalized_candidates[name]
        if cand is None:
            continue
        if spec["type"] == "list" and len(cand) == 0:
            continue
        desc = _field_desc(spec) or name.replace("_", " ")
        ref_hint = f" (reference_date={reference_date})" if reference_date else ""
        verify_questions[f"verify_{name}"] = {
            "type": "noul",
            "instructions": (
                f"Given the evidence{ref_hint}, is {json.dumps(cand, ensure_ascii=False)} "
                f"the exact and faithful extracted value for field '{name}' ({desc})?"
            ),
            "criteria": {
                "true": "Yes, accurate and supported by the evidence.",
                "false": "No, inaccurate or unsupported.",
            },
        }
    verify_scores = {}
    if verify_questions:
        sys1_ver = run_systemone(
            exchange,
            {
                "model": exchange.app.response_model,
                "state": state,
                "questions": verify_questions,
                **extra,
            },
            deadline,
        )
        input_tokens += sys1_ver["usage"]["input_tokens"]
        passes += 1
        for name, _ in value_fields:
            key = f"verify_{name}"
            if key in sys1_ver["answers"]:
                verify_scores[name] = float(sys1_ver["answers"][key]["noul"])

    for name, spec in value_fields:
        ftype = spec["type"]
        p_null = p_null_map[name]
        threshold = float(spec.get("null_threshold", 0.5))
        cand = normalized_candidates[name]
        if ftype == "list":
            if cand and name in verify_scores:
                conf = min(1.0 - p_null, verify_scores[name])
            elif p_null >= threshold:
                conf = p_null
            else:
                conf = max(0.0, 1.0 - p_null)
            ans = {
                "type": "list",
                "value": [] if p_null >= threshold else cand,
                "confidence": conf,
            }
            if spec.get("items", "text") == "text":
                ans["spans"] = (
                    [] if p_null >= threshold else span_candidates.get(name, [])
                )
            answers[name] = ans
            continue

        absent = cand is None or p_null >= threshold
        if cand is None:
            conf = p_null
        else:
            p_ver = verify_scores.get(name, 1.0 - p_null)
            conf = min(1.0 - p_null, p_ver)
        ans = {
            "type": ftype,
            "value": None if absent else cand,
            "guess": cand,
            "confidence": conf,
            "p_null": p_null,
        }
        if ftype == "text" and not absent and name in span_candidates:
            ans["span"] = span_candidates[name]
        if ftype == "number" and spec.get("unit") and not absent:
            ans["unit"] = spec["unit"]
        answers[name] = ans

    # 5. Zero-token CDF quantile scoring for estimate & forecast fields.
    if quant_fields:
        q_questions = {}
        q_meta = {}
        for name, spec in quant_fields:
            ftype = spec["type"]
            lo = float(spec["min"])
            hi = float(spec["max"])
            scale = spec.get("scale", "linear")
            edges = _bucket_edges(lo, hi, scale, _QUANT_BUCKETS)
            criteria = {
                "below": f"Strictly below {_fmt_bound(lo)}",
                **{
                    f"b{i}": f"Between {_fmt_bound(edges[i])} and {_fmt_bound(edges[i + 1])}"
                    for i in range(_QUANT_BUCKETS)
                },
                "above": f"Strictly above {_fmt_bound(hi)}",
            }
            desc = _field_desc(spec) or name.replace("_", " ")
            horizon = spec.get("horizon", 1) if ftype == "forecast" else 1
            for h in range(horizon):
                qid = f"q_{name}_{h}"
                step_hint = (
                    f" (step {h + 1} of {horizon})"
                    if ftype == "forecast" and horizon > 1
                    else ""
                )
                q_questions[qid] = {
                    "type": "choice",
                    "instructions": (
                        f"Estimate the numeric range for '{name}'{step_hint}: {desc}"
                    ),
                    "criteria": criteria,
                }
                q_meta[qid] = (name, spec, edges, scale, horizon)

        sys1_quant = run_systemone(
            exchange,
            {
                "model": exchange.app.response_model,
                "state": state,
                "questions": q_questions,
                **extra,
            },
            deadline,
        )
        input_tokens += sys1_quant["usage"]["input_tokens"]
        passes += 1

        grouped = {}
        for qid, (name, spec, edges, scale, horizon) in q_meta.items():
            prob_map = sys1_quant["answers"][qid]["probabilities"]
            probs = (
                [prob_map["below"]]
                + [prob_map[f"b{i}"] for i in range(_QUANT_BUCKETS)]
                + [prob_map["above"]]
            )
            med = _cdf_quantile(edges, probs, scale, 0.50)
            p10 = _cdf_quantile(edges, probs, scale, 0.10)
            p90 = _cdf_quantile(edges, probs, scale, 0.90)
            p_below = float(probs[0])
            p_above = float(probs[-1])
            conf = float(sys1_quant["answers"][qid]["confidence"])
            grouped.setdefault(name, []).append(
                (med, p10, p90, p_below, p_above, conf, spec, horizon)
            )

        for name, items in grouped.items():
            spec = items[0][6]
            horizon = items[0][7]
            if spec["type"] == "forecast" and horizon > 1:
                meds = [it[0] for it in items]
                answers[name] = {
                    "type": "forecast",
                    "value": meds,
                    "median": meds,
                    "p10": [it[1] for it in items],
                    "p90": [it[2] for it in items],
                    "confidence": sum(it[5] for it in items) / len(items),
                }
            elif spec["type"] == "forecast":
                med, p10, p90, _, _, conf, _, _ = items[0]
                answers[name] = {
                    "type": "forecast",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "confidence": conf,
                }
            else:
                med, p10, p90, p_below, p_above, conf, _, _ = items[0]
                answers[name] = {
                    "type": "estimate",
                    "value": med,
                    "median": med,
                    "p10": p10,
                    "p90": p90,
                    "p_below": p_below,
                    "p_above": p_above,
                    "confidence": conf,
                }

    out = {
        "model": exchange.app.response_model,
        "answers": answers,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "passes": passes,
        },
    }
    if options.get("return_state_text"):
        out["state_text"] = state
    exchange.send_json(200, out)
