"""Bounded diagnostic events. Never record images, transcripts or credentials."""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from collections.abc import Mapping

RUN_ID = uuid.uuid4().hex[:12]
_PRIVATE = ("key", "token", "authorization", "password", "image", "jpeg", "base64", "transcript", "prompt", "reply", "text")


def _safe(value, depth=0):
    if depth > 4:
        return "[depth-limit]"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if not isinstance(value, float) or math.isfinite(value) else None
    if isinstance(value, str):
        return value[:160]
    if isinstance(value, Mapping):
        return {str(k)[:64]: _safe(v, depth + 1) for k, v in list(value.items())[:32]
                if not any(part in str(k).lower() for part in _PRIVATE)}
    if isinstance(value, (list, tuple)):
        return [_safe(item, depth + 1) for item in value[:16]]
    return f"[{type(value).__name__}]"


def trace_event(logger: logging.Logger, event: str, *, level=logging.INFO, **fields) -> None:
    """Emit one JSON object into the existing rotating control.log."""
    record = {"schema": 1, "run_id": RUN_ID, "event": event[:96],
              "monotonic_s": round(time.monotonic(), 4), **_safe(fields)}
    logger.log(level, "robot_event %s", json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
