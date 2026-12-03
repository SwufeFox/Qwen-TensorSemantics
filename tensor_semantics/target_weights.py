"""Locate the answer value in a serialized JSON training target."""
import json
import math
import re

_SPACE = re.compile(r"[ \t\r\n]*")
_DECODER = json.JSONDecoder()


def _answer_span(text):
    pos = _SPACE.match(text).end()
    if text[pos:pos + 1] != "{":
        raise ValueError("expected a top-level JSON object")
    seen = set()
    answer_span = None
    while True:
        key, pos = _DECODER.raw_decode(text, _SPACE.match(text, pos + 1).end())
        pos = _SPACE.match(text, pos).end()
        if not isinstance(key, str) or key in seen or text[pos:pos + 1] != ":":
            raise ValueError("expected a unique JSON object key and colon")
        seen.add(key)
        start = _SPACE.match(text, pos + 1).end()
        value, end = _DECODER.raw_decode(text, start)
        if key == "answer":
            if type(value) not in (bool, int, float, str, type(None)) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError("expected a finite scalar JSON answer or null")
            answer_span = (start, end)
        pos = _SPACE.match(text, end).end()
        delimiter = text[pos:pos + 1]
        if delimiter == "}":
            break
        if delimiter != ",":
            raise ValueError("expected a JSON object separator")
    if answer_span is None or _SPACE.match(text, pos + 1).end() != len(text):
        raise ValueError("expected one top-level answer in a complete JSON object")
    return answer_span


def answer_token_weights(tokenizer, text, multiplier):
    """Return tokens and weights, increasing only tokens overlapping the answer value."""
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("answer multiplier must be finite and positive")
    start, end = _answer_span(text)
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    weighted = [a < b and a < end and b > start for a, b in encoding["offset_mapping"]]
    if not any(weighted):
        raise ValueError("tokenizer offsets do not cover the answer value")
    weights = [float(multiplier) if selected else 1.0 for selected in weighted]
    return encoding["input_ids"], weights
