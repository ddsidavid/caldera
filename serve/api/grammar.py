"""The `grammar` key of an engine request: what the engine builds its constraint from.

Sent only for a request with tools or a JSON response format, and only when the server option is on or the request
sets strict: true on the schema or on a tool function. A JSON format with tools offered (tool_choice auto) holds the
answer to tool calls or the JSON value; a forced call keeps the tools grammar alone. For a model that thinks in blocks
of its reply, a request whose thinking is off also says "think": false (Service.run): it answers at once. Without any
grammar that request sends {"kind": "text", "calls": <tools offered>, "think": false}."""
from __future__ import annotations

import json
import threading
from collections import OrderedDict

from serve.frontend import tool_choice_of, tools_cache_key

REQUEST_KEY = "_grammar"        # in the request dict handed to the engine
GPROMPT_KEY = "_gprompt"        # token count of the original prompt when generated/forced tokens follow it


def _strict(value) -> bool:
    """True when a tool list (any API shape, namespaces included) or a schema spec has strict: true."""
    if isinstance(value, dict):
        return value.get("strict") is True or _strict(value.get("function")) or _strict(value.get("tools"))
    if isinstance(value, list):
        return any(_strict(v) for v in value)
    return False


def _as_function(tool: dict) -> dict:
    """A tool in the OpenAI function-object shape."""
    return tool if tool.get("type") == "function" and isinstance(tool.get("function"), dict) \
        else {"type": "function", "function": tool}


def grammar_spec(enabled: bool, tools, tool_choice, raw_tools, response_format) -> dict | None:
    """The `grammar` value for a request, or None. `tools`: the tools offered (None when there are none or
    tool_choice is none); `raw_tools`: the request's tools as received, for strict; `response_format`: the chat
    path's shape ({"type": "json_schema", "json_schema": {...}} or {"type": "json_object"}), None for text.
    A JSON format with tools under tool_choice auto: the answer is tool calls or the JSON value."""
    answer = None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_schema":
        spec = response_format.get("json_schema") or {}
        if enabled or spec.get("strict") is True:
            answer = {"kind": "json_schema", "schema": spec["schema"]}
    elif kind == "json_object" and enabled:
        answer = {"kind": "json_object"}
    if not tools:
        return answer
    if (isinstance(raw_tools, list) and len(raw_tools) == len(tools) and
            all(isinstance(r, dict) and r.get("type") == "function" and r.get("function") is t
                for r, t in zip(raw_tools, tools))):
        calls = raw_tools
    elif all(isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict) for t in tools):
        calls = tools
    else:
        calls = [_as_function(t) for t in tools]
    kind_tc, forced_name = tool_choice_of(tool_choice)
    if answer and kind_tc == "auto":
        return dict(answer, tools=calls)
    if enabled or _strict(raw_tools):
        tc = "auto" if tool_choice is None else tool_choice
        if kind_tc == "named" and isinstance(tool_choice, dict) and tool_choice.get("namespace"):
            tc = {"type": "function", "function": {"name": forced_name}}
        return {"kind": "tools", "tools": calls, "tool_choice": tc}
    return None


def unenforced(enabled: bool, response_format) -> bool:
    """True when response_format asks for JSON output but the request would get no grammar key."""
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    return kind in ("json_schema", "json_object") and grammar_spec(enabled, None, None, None, response_format) is None


_EKEY_LOCK = threading.Lock()
_EKEY_CACHE: OrderedDict[tuple, str] = OrderedDict()


def engine_key(spec: dict | None) -> str:
    """The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the line is split at spaces)."""
    if not spec:
        return ""
    if (isinstance(spec, dict) and spec.get("kind") == "tools" and isinstance(spec.get("tools"), list)
            and len(spec["tools"]) >= 8 and set(spec.keys()) <= {"kind", "tools", "tool_choice", "think"}):
        tkey = tools_cache_key(spec["tools"])
        tc = spec.get("tool_choice")
        tc_key = tc if isinstance(tc, str) or tc is None else json.dumps(tc, separators=(",", ":"), sort_keys=True)
        ckey = (tkey, tc_key, spec.get("think"))
        with _EKEY_LOCK:
            hit = _EKEY_CACHE.get(ckey)
            if hit is not None:
                _EKEY_CACHE.move_to_end(ckey)
                return hit
        text = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        res = " grammar=" + text.replace(" ", "\\u0020")
        with _EKEY_LOCK:
            _EKEY_CACHE[ckey] = res
            _EKEY_CACHE.move_to_end(ckey)
            while len(_EKEY_CACHE) > 16:
                _EKEY_CACHE.popitem(last=False)
        return res
    text = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return " grammar=" + text.replace(" ", "\\u0020")


def gprompt_key(gprompt) -> str:
    """The engine protocol's ` gprompt=<N>` when generated or forced tokens already follow the prompt."""
    return f" gprompt={int(gprompt)}" if gprompt is not None and int(gprompt) > 0 else ""

