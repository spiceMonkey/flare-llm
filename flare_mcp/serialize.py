"""Units and JSON safety for tool results.

The library works in seconds, bytes and tokens per second. Results leave the server in ms, GB (decimal) and
tokens per second, with the unit in the field name. JSON has no infinity or NaN: such a value becomes null and
its path is listed, with the reason, under "nulls".
"""

from __future__ import annotations

import math
from typing import Any

__all__ = ["ms", "gb", "json_safe"]


def ms(seconds: float) -> float:
    return seconds * 1e3


def gb(n_bytes: float) -> float:
    return n_bytes / 1e9


def json_safe(obj: Any, nulls: dict[str, str], path: str = "") -> Any:
    """`obj` with every non-finite float replaced by None; each replaced path is recorded in `nulls`."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        nulls[path or "/"] = "infinite" if math.isinf(obj) else "not a number"
        return None
    if isinstance(obj, dict):
        return {k: json_safe(v, nulls, f"{path}/{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v, nulls, f"{path}/{i}") for i, v in enumerate(obj)]
    raise TypeError(f"not JSON: {type(obj).__name__} at {path or '/'}")
