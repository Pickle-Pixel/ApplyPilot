"""Optional LangSmith tracing for LLM calls.

Enabled when the `langsmith` package is installed and LANGSMITH_TRACING=true.
Set LANGSMITH_API_KEY (and optionally LANGSMITH_PROJECT) in your .env.

- wrap_client(): wraps an Anthropic client so every messages.create call is
  logged with its prompt, response, model, latency, and token usage.
- traceable(): decorator for pipeline steps (score / tailor / cover letter ...)
  so each job shows up as one trace with its Claude calls nested inside.
  When tracing is off, both are no-ops.
"""

from __future__ import annotations

import functools
import os

try:
    from langsmith import traceable as _ls_traceable
    from langsmith.wrappers import wrap_anthropic as _ls_wrap_anthropic
except ImportError:  # langsmith not installed
    _ls_traceable = None
    _ls_wrap_anthropic = None


def tracing_enabled() -> bool:
    flag = os.environ.get("LANGSMITH_TRACING") or os.environ.get("LANGCHAIN_TRACING_V2") or ""
    return _ls_traceable is not None and flag.strip().lower() in ("1", "true", "yes")


def wrap_client(client):
    """Wrap an anthropic.Anthropic client for LangSmith if tracing is enabled."""
    if tracing_enabled():
        return _ls_wrap_anthropic(client)
    return client


# Inputs that are large and already visible in the nested LLM call's prompt.
_DROP_INPUTS = {"resume_text", "original_text", "profile", "page"}
_JOB_FIELDS = ("title", "company", "site", "location", "url")
_MAX_STR = 2000


def _summarize_inputs(inputs: dict) -> dict:
    out = {}
    for key, value in inputs.items():
        if key in _DROP_INPUTS:
            continue
        if key == "job" and isinstance(value, dict):
            out["job"] = {f: value.get(f) for f in _JOB_FIELDS if value.get(f)}
        elif isinstance(value, str) and len(value) > _MAX_STR:
            out[key] = value[:_MAX_STR] + f"... [{len(value)} chars]"
        elif isinstance(value, (str, int, float, bool, type(None))):
            out[key] = value
        else:
            out[key] = f"<{type(value).__name__}>"
    return out


def traceable(name: str, run_type: str = "chain"):
    """Decorator that creates a LangSmith run when tracing is enabled."""

    def decorator(fn):
        if _ls_traceable is None:
            return fn
        traced = _ls_traceable(name=name, run_type=run_type, process_inputs=_summarize_inputs)(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if tracing_enabled():
                return traced(*args, **kwargs)
            return fn(*args, **kwargs)

        return wrapper

    return decorator
