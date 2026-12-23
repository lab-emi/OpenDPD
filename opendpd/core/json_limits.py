"""An explicit nesting limit for JSON that arrives from outside the process.

Where ``json.loads`` itself gives up on nesting depends on the interpreter: CPython 3.11 stops near 1,000 levels,
3.12 below 10,000, 3.15 reads 100,000 and only stops when the C stack is full. The same bytes must get the same
answer everywhere, so the depth is checked before the parser sees them.
"""

from __future__ import annotations

import json
import re
from itertools import accumulate
from typing import Any

# No OpenDPD document nests deeper than about ten levels. Below 1,000 the limit also holds on CPython 3.11,
# whose parser shares its recursion limit with the Python frames that call it.
MAX_JSON_DEPTH = 512
# Possessive, and an unterminated string runs to the end: one pass over the bytes, whatever they contain.
_STRING = re.compile(rb'"(?:[^"\\]++|\\.)*+"?', re.DOTALL)
_NOT_A_BRACKET = bytes(b for b in range(256) if b not in b"[]{}")
_STEP = {ord("["): 1, ord("{"): 1, ord("]"): -1, ord("}"): -1}


def json_problem(data: bytes) -> str | None:
    """Why ``data`` is refused before parsing, or None. Everything else about its syntax is the parser's business."""
    if b"\0" in data:                # never in UTF-8 JSON; UTF-16/32, which json.loads would guess, hides brackets from the count
        return "JSON must be UTF-8 text without NUL bytes"
    if data.count(b"[") + data.count(b"{") > MAX_JSON_DEPTH:
        brackets = _STRING.sub(b"", data).translate(None, _NOT_A_BRACKET)
        if max(accumulate(map(_STEP.__getitem__, brackets)), default=0) > MAX_JSON_DEPTH:
            return f"JSON nested deeper than {MAX_JSON_DEPTH} levels is not accepted"
    return None


def loads_limited(data: bytes) -> Any:
    """``json.loads`` for bytes from outside; everything it refuses is a ValueError."""
    problem = json_problem(data)
    if problem:
        raise ValueError(problem)
    return json.loads(data)
