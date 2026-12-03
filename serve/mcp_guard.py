"""Opt-in MCP runtime reliability guard for Caldera App Builder / coding sessions.

Addresses real App Builder agent failure modes without changing stock server behavior:

  * Literal text tool-result normalization (`normalize_tool_result_text`): unwraps
    double-JSON-encoded string tool/file/preview results into literal text while
    preserving valid JSON objects and arrays cleanly.
  * Duplicate-identical-call circuit breaker (`DuplicateCallTracker`): hashes normalized
    `(tool_name, canonical_args, result_digest)` across turns; when the same
    `(tool_name, args)` repeats >= `max_repeats` (default 2) with an identical/unchanged
    result, emits a structured corrective intervention payload telling the model to
    adjust offset/parameters, consult its Block-2 tool ledger, or advance to the next step.
  * Strict MCP schema validator (`validate_tool_call`): validates tool calls against the
    registered tool catalog (`name`, `required`, `type`, `enum`, `const`, `pattern`,
    numeric/string/array bounds, `additionalProperties`, `oneOf`/`anyOf`/`allOf`).
  * Compact tool-ledger extractor (`extract_ledger_entry`): distills verbose
    `workspace_describe`, `workspace_read`, `workspace_query`, `workspace_docs_search`,
    and `workspace_build_status` responses into concise 1-3 line Block-2 ledger entries.
"""
from __future__ import annotations

import copy
import difflib
import json
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from serve.context_blocks import (
    ToolLedgerEntry,
    canonical_json_dumps,
    canonicalize_schema,
    pair_tool_calls,
    sha256_text,
    tool_name_of,
)


INTERVENTION_OPEN = "[MCP GUARD: DUPLICATE CALL INTERVENTION]"
INTERVENTION_CLOSE = "[/MCP GUARD]"
_INTERVENTION_RE = re.compile(
    r"\n*" + re.escape(INTERVENTION_OPEN) + r".*?" + re.escape(INTERVENTION_CLOSE),
    re.DOTALL,
)
_SLICE_PARAM_KEYS = frozenset({
    "offset", "limit", "start", "end", "start_line", "end_line", "line_start", "line_end",
    "max_chars", "max_length", "length", "chars", "bytes", "cursor", "page", "chunk", "top",
})


# ------------------------------------------------------------------------------------------------ literal text normalization
def normalize_tool_result_text_ex(value: Any, *, max_unwraps: int = 3) -> tuple[str, bool]:
    """Normalize a tool result to literal text, returning `(text, changed)`.

    Unwraps double-JSON-encoded string literals (e.g. `json.dumps("def f():\\n  pass")`)
    into literal text while preserving valid JSON objects (`{...}`), arrays (`[...]`),
    primitives, and already-literal text unchanged.
    """
    if value is None:
        return "", False
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False), False
    if not isinstance(value, str):
        return str(value), False

    cur = value
    changed = False
    for _ in range(max(0, max_unwraps)):
        stripped = cur.strip()
        if len(stripped) < 2 or not (stripped.startswith('"') and stripped.endswith('"')):
            break
        try:
            parsed = json.loads(stripped)
        except ValueError:
            break
        if not isinstance(parsed, str):
            break
        cur = parsed
        changed = True
    return cur, changed


def normalize_tool_result_text(value: Any, *, max_unwraps: int = 3) -> str:
    """Prevent double JSON-encoding of string-valued tool/file/preview results while
    preserving valid JSON objects cleanly."""
    text, _ = normalize_tool_result_text_ex(value, max_unwraps=max_unwraps)
    return text


def normalize_tool_result_content(content: Any) -> tuple[Any, bool]:
    """Normalize message/tool-result content (string or multimodal content-part list)."""
    if isinstance(content, str):
        return normalize_tool_result_text_ex(content)
    if isinstance(content, list):
        changed = False
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", None) and isinstance(part.get("text"), str):
                text, c = normalize_tool_result_text_ex(part["text"])
                if c:
                    changed = True
                    out.append({**part, "text": text})
                else:
                    out.append(part)
            else:
                out.append(part)
        return out, changed
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False), False
    return content, False


def strip_guard_intervention(text: str) -> str:
    """Remove any previously appended MCP Guard intervention block for idempotent hashing."""
    if INTERVENTION_OPEN not in text:
        return text
    return _INTERVENTION_RE.sub("", text).rstrip()


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(canonical_json_dumps(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        return canonical_json_dumps(content)
    return str(content)


def _normalize_args(args: dict | str | None) -> dict:
    if isinstance(args, dict):
        return canonicalize_schema(args)
    if isinstance(args, str) and args.strip():
        try:
            parsed = json.loads(args)
            if isinstance(parsed, dict):
                return canonicalize_schema(parsed)
            return {"_value": canonicalize_schema(parsed)}
        except ValueError:
            return {"_raw": args}
    return {}


# ------------------------------------------------------------------------------------------------ duplicate-call breaker
@dataclass(frozen=True)
class InterventionPayload:
    """Structured corrective intervention emitted when a tool call loops with unchanged output."""
    kind: str
    tool_name: str
    repeat_count: int
    args_digest: str
    result_digest: str
    call_hash: str
    diagnosis: str
    suggested_actions: tuple[str, ...]
    message: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "tool_name": self.tool_name,
            "repeat_count": self.repeat_count,
            "args_digest": self.args_digest,
            "result_digest": self.result_digest,
            "call_hash": self.call_hash,
            "diagnosis": self.diagnosis,
            "suggested_actions": list(self.suggested_actions),
            "message": self.message,
        }

    def to_text(self) -> str:
        lines = [
            INTERVENTION_OPEN,
            f"tool={self.tool_name} repeat_count={self.repeat_count} call_hash={self.call_hash[:12]}",
            f"diagnosis: {self.diagnosis}",
            "next_actions:",
        ]
        lines.extend(f"- {act}" for act in self.suggested_actions)
        lines.append(INTERVENTION_CLOSE)
        return "\n".join(lines)


@dataclass(frozen=True)
class DuplicateCallDecision:
    """Result of evaluating one tool invocation against the duplicate-call circuit breaker."""
    triggered: bool
    tool_name: str
    repeat_count: int
    total_calls: int
    args_digest: str
    result_digest: str
    call_hash: str
    intervention: InterventionPayload | None = None


@dataclass(frozen=True)
class DuplicateScanResult:
    """Result of scanning a conversation message history for duplicate identical tool calls."""
    messages: list[dict]
    triggered_count: int
    decisions: tuple[DuplicateCallDecision, ...]


def _build_intervention(
    tool_name: str,
    args: dict,
    repeat_count: int,
    args_digest: str,
    result_digest: str,
    call_hash: str,
) -> InterventionPayload:
    slice_keys = sorted(k for k in args.keys() if k.lower() in _SLICE_PARAM_KEYS)
    diagnosis = (
        f"Tool '{tool_name}' was called {repeat_count} times with identical arguments "
        f"and returned an unchanged result."
    )
    actions: list[str] = []
    if slice_keys:
        keys_str = ", ".join(slice_keys)
        actions.append(
            f"Adjust pagination/slice parameters ({keys_str}) — e.g., advance offset or increase limit "
            f"— instead of re-reading the exact same slice."
        )
    else:
        actions.append(
            "Change the tool parameters (target, query, offset, or filter) if you need different data; "
            "do not repeat the identical call."
        )
    actions.append(
        "Consult your Block-2 working-state tool ledger and prior tool output already in context."
    )
    actions.append(
        "Advance to the next build/implementation step (define schema/views/roles, edit code, or verify)."
    )
    message = f"{diagnosis} " + " ".join(actions)
    return InterventionPayload(
        kind="duplicate_call_circuit_breaker",
        tool_name=tool_name,
        repeat_count=repeat_count,
        args_digest=args_digest,
        result_digest=result_digest,
        call_hash=call_hash,
        diagnosis=diagnosis,
        suggested_actions=tuple(actions),
        message=message,
    )


@dataclass
class _CallState:
    last_result_digest: str
    repeat_count: int
    total_calls: int
    last_triple_hash: str


class DuplicateCallTracker:
    """Circuit breaker hashing `(tool_name, canonical_args, result_digest)` across turns.

    Triggers when the same `(tool_name, args)` is called >= `max_repeats` (default 2) with
    an identical/unchanged result. If the result changes (e.g., build finished or file was
    edited), the consecutive unchanged repeat counter resets to 1.
    """

    def __init__(
        self,
        *,
        max_repeats: int = 2,
        max_sessions: int = 256,
        max_entries_per_session: int = 512,
    ):
        if max_repeats < 2:
            raise ValueError("max_repeats must be >= 2")
        self.max_repeats = max_repeats
        self.max_sessions = max(1, max_sessions)
        self.max_entries_per_session = max(1, max_entries_per_session)
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, OrderedDict[str, _CallState]] = OrderedDict()
        self._total_recorded = 0
        self._total_triggered = 0

    @staticmethod
    def fingerprint_call(tool_name: str, args: dict | str | None, result: Any) -> tuple[dict, str, str, str, str]:
        """Return `(norm_args, call_key, args_digest, result_digest, triple_hash)`."""
        norm_args = _normalize_args(args)
        canon_args = canonical_json_dumps(norm_args)
        args_digest = sha256_text(canon_args)
        call_key = sha256_text(f"{tool_name}\0{canon_args}")
        clean_res = strip_guard_intervention(normalize_tool_result_text(_content_to_text(result)))
        result_digest = sha256_text(clean_res)
        triple_hash = sha256_text(f"{tool_name}\0{canon_args}\0{result_digest}")
        return norm_args, call_key, args_digest, result_digest, triple_hash

    def record(
        self,
        session_id: str,
        tool_name: str,
        args: dict | str | None,
        result: Any,
    ) -> DuplicateCallDecision:
        """Record one tool invocation for `session_id` and return a circuit-breaker decision."""
        sid = session_id or "__default__"
        norm_args, call_key, args_digest, result_digest, triple_hash = self.fingerprint_call(
            tool_name, args, result
        )
        with self._lock:
            table = self._sessions.get(sid)
            if table is None:
                table = OrderedDict()
                self._sessions[sid] = table
            else:
                self._sessions.move_to_end(sid)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)

            state = table.get(call_key)
            if state is None:
                state = _CallState(
                    last_result_digest=result_digest,
                    repeat_count=1,
                    total_calls=1,
                    last_triple_hash=triple_hash,
                )
                table[call_key] = state
            else:
                table.move_to_end(call_key)
                state.total_calls += 1
                if state.last_result_digest == result_digest:
                    state.repeat_count += 1
                else:
                    state.last_result_digest = result_digest
                    state.repeat_count = 1
                state.last_triple_hash = triple_hash
            while len(table) > self.max_entries_per_session:
                table.popitem(last=False)

            self._total_recorded += 1
            triggered = state.repeat_count >= self.max_repeats
            if triggered:
                self._total_triggered += 1
            repeat_count = state.repeat_count
            total_calls = state.total_calls

        intervention = (
            _build_intervention(tool_name, norm_args, repeat_count, args_digest, result_digest, triple_hash)
            if triggered
            else None
        )
        return DuplicateCallDecision(
            triggered=triggered,
            tool_name=tool_name,
            repeat_count=repeat_count,
            total_calls=total_calls,
            args_digest=args_digest,
            result_digest=result_digest,
            call_hash=triple_hash,
            intervention=intervention,
        )

    def scan_messages(
        self,
        messages: list[dict],
        *,
        session_id: str | None = None,
        annotate: bool = True,
    ) -> DuplicateScanResult:
        """Deterministically scan a replayed conversation history for duplicate identical calls.

        Because OpenAI/Anthropic clients resend the entire message history on every turn,
        scanning in order guarantees that any duplicate occurrence at message index `m`
        receives the exact same annotation across turns — keeping earlier turns byte-stable
        for GPU KV prefix caching while remaining idempotent on already-annotated messages.
        """
        # C-27: Copy-on-write shallow copy (avoids O(N) recursive deepcopy of 150K-tok histories).
        out = list(messages)
        spans = pair_tool_calls(out)
        if not spans:
            return DuplicateScanResult(messages=out, triggered_count=0, decisions=())

        local_state: dict[str, _CallState] = {}
        decisions: list[DuplicateCallDecision] = []
        triggered_count = 0

        for span in spans:
            msg = out[span.tool_index]
            raw_content = msg.get("content")
            norm_args, call_key, args_digest, result_digest, triple_hash = self.fingerprint_call(
                span.tool_name, span.arguments, raw_content
            )
            st = local_state.get(call_key)
            if st is None:
                st = _CallState(result_digest, 1, 1, triple_hash)
                local_state[call_key] = st
            else:
                st.total_calls += 1
                if st.last_result_digest == result_digest:
                    st.repeat_count += 1
                else:
                    st.last_result_digest = result_digest
                    st.repeat_count = 1
                st.last_triple_hash = triple_hash

            triggered = st.repeat_count >= self.max_repeats
            intervention = (
                _build_intervention(
                    span.tool_name, norm_args, st.repeat_count, args_digest, result_digest, triple_hash
                )
                if triggered
                else None
            )
            decision = DuplicateCallDecision(
                triggered=triggered,
                tool_name=span.tool_name,
                repeat_count=st.repeat_count,
                total_calls=st.total_calls,
                args_digest=args_digest,
                result_digest=result_digest,
                call_hash=triple_hash,
                intervention=intervention,
            )
            decisions.append(decision)
            if triggered:
                triggered_count += 1
                if annotate and intervention is not None:
                    copied = dict(msg)
                    if isinstance(copied.get("content"), list):
                        copied["content"] = list(copied["content"])
                    self._annotate_message(copied, intervention.to_text())
                    out[span.tool_index] = copied

        if session_id:
            with self._lock:
                self._sessions[session_id] = OrderedDict(local_state.items())
                self._sessions.move_to_end(session_id)
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
                self._total_recorded += len(spans)
                self._total_triggered += triggered_count

        return DuplicateScanResult(messages=out, triggered_count=triggered_count, decisions=tuple(decisions))

    @staticmethod
    def _annotate_message(msg: dict, note: str) -> None:
        content = msg.get("content")
        if isinstance(content, str):
            if INTERVENTION_OPEN in content:
                return
            msg["content"] = f"{content}\n\n{note}" if content else note
        elif isinstance(content, list):
            if any(isinstance(p, dict) and INTERVENTION_OPEN in str(p.get("text") or "") for p in content):
                return
            content.append({"type": "text", "text": "\n\n" + note})
        else:
            base = _content_to_text(content)
            msg["content"] = f"{base}\n\n{note}" if base else note

    def reset(self, session_id: str | None = None) -> None:
        with self._lock:
            if session_id is None:
                self._sessions.clear()
                self._total_recorded = 0
                self._total_triggered = 0
            else:
                self._sessions.pop(session_id, None)

    def stats(self) -> dict:
        with self._lock:
            return {
                "max_repeats": self.max_repeats,
                "active_sessions": len(self._sessions),
                "calls_recorded": self._total_recorded,
                "duplicates_intercepted": self._total_triggered,
            }


# ------------------------------------------------------------------------------------------------ strict schema validator
@dataclass(frozen=True)
class ValidationErrorItem:
    path: str
    code: str
    message: str

    def to_dict(self) -> dict:
        return {"path": self.path, "code": self.code, "message": self.message}


@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    tool_name: str
    errors: tuple[ValidationErrorItem, ...] = ()
    normalized_args: dict | None = None

    def to_dict(self) -> dict:
        return {
            "valid": self.valid,
            "tool_name": self.tool_name,
            "errors": [e.to_dict() for e in self.errors],
        }

    def summary(self) -> str:
        if self.valid:
            return f"ok: {self.tool_name}"
        lines = [f"{self.tool_name} invalid ({len(self.errors)} error(s)):"]
        lines.extend(f"- {e.path}: [{e.code}] {e.message}" for e in self.errors[:8])
        return "\n".join(lines)


class ToolCatalog:
    """Indexed lookup of registered MCP / OpenAI / Anthropic tool schemas."""

    def __init__(self, tools: list[dict] | None = None):
        self._schemas: dict[str, dict] = {}
        self._raw: dict[str, dict] = {}
        for tool in tools or []:
            if not isinstance(tool, dict):
                continue
            name = tool_name_of(tool)
            if not name:
                continue
            fn = tool.get("function", tool) if tool.get("type") == "function" and isinstance(tool.get("function"), dict) else tool
            schema = fn.get("parameters")
            if schema is None:
                schema = fn.get("inputSchema")
            if schema is None:
                schema = fn.get("input_schema")
            self._schemas[name] = schema if isinstance(schema, dict) else {"type": "object", "properties": {}}
            self._raw[name] = tool

    def __len__(self) -> int:
        return len(self._schemas)

    def __contains__(self, name: str) -> bool:
        return name in self._schemas

    def names(self) -> list[str]:
        return sorted(self._schemas.keys())

    def schema_of(self, name: str) -> dict | None:
        return self._schemas.get(name)


def _strict_equal(a: Any, b: Any) -> bool:
    """JSON-type-strict equality (so bool True != int 1 and False != 0)."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def _validate_node(value: Any, schema: dict, path: str, errors: list[ValidationErrorItem]) -> None:
    if not isinstance(schema, dict):
        return

    if value is None and schema.get("nullable") is True:
        return

    # Type check (scalar or union list)
    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = expected_type if isinstance(expected_type, list) else [expected_type]
        if not any(_matches_json_type(value, t) for t in allowed if isinstance(t, str)):
            got = "null" if value is None else "boolean" if isinstance(value, bool) else type(value).__name__
            errors.append(
                ValidationErrorItem(
                    path=path,
                    code="type_mismatch",
                    message=f"expected type {expected_type!r}, got {got}",
                )
            )
            return

    # Enum / const checks
    if "const" in schema and not _strict_equal(value, schema["const"]):
        errors.append(
            ValidationErrorItem(
                path=path,
                code="const_mismatch",
                message=f"expected constant {schema['const']!r}, got {value!r}",
            )
        )
    if "enum" in schema and isinstance(schema["enum"], list):
        if not any(_strict_equal(value, choice) for choice in schema["enum"]):
            errors.append(
                ValidationErrorItem(
                    path=path,
                    code="enum_mismatch",
                    message=f"value {value!r} is not one of {schema['enum']!r}",
                )
            )

    # String constraints
    if isinstance(value, str):
        min_len = schema.get("minLength")
        max_len = schema.get("maxLength")
        if isinstance(min_len, int) and len(value) < min_len:
            errors.append(ValidationErrorItem(path, "min_length", f"length {len(value)} < minLength {min_len}"))
        if isinstance(max_len, int) and len(value) > max_len:
            errors.append(ValidationErrorItem(path, "max_length", f"length {len(value)} > maxLength {max_len}"))
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                if re.search(pattern, value) is None:
                    errors.append(
                        ValidationErrorItem(path, "pattern_mismatch", f"value {value!r} does not match pattern {pattern!r}")
                    )
            except re.error:
                pass

    # Numeric constraints
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        ex_min = schema.get("exclusiveMinimum")
        ex_max = schema.get("exclusiveMaximum")
        if isinstance(minimum, (int, float)) and value < minimum:
            errors.append(ValidationErrorItem(path, "minimum", f"value {value} < minimum {minimum}"))
        if isinstance(maximum, (int, float)) and value > maximum:
            errors.append(ValidationErrorItem(path, "maximum", f"value {value} > maximum {maximum}"))
        if isinstance(ex_min, (int, float)) and value <= ex_min:
            errors.append(ValidationErrorItem(path, "exclusive_minimum", f"value {value} <= exclusiveMinimum {ex_min}"))
        if isinstance(ex_max, (int, float)) and value >= ex_max:
            errors.append(ValidationErrorItem(path, "exclusive_maximum", f"value {value} >= exclusiveMaximum {ex_max}"))

    # Array constraints
    if isinstance(value, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(ValidationErrorItem(path, "min_items", f"array has {len(value)} items, minItems is {min_items}"))
        if isinstance(max_items, int) and len(value) > max_items:
            errors.append(ValidationErrorItem(path, "max_items", f"array has {len(value)} items, maxItems is {max_items}"))
        if schema.get("uniqueItems") is True:
            seen_items: list[str] = []
            for idx, elem in enumerate(value):
                key = f"{type(elem).__name__}:{canonical_json_dumps(elem)}"
                if key in seen_items:
                    errors.append(ValidationErrorItem(f"{path}[{idx}]", "unique_items", "duplicate array item"))
                    break
                seen_items.append(key)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(value):
                _validate_node(elem, item_schema, f"{path}[{idx}]", errors)

    # Object constraints
    if isinstance(value, dict):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        for req_key in required:
            if isinstance(req_key, str) and req_key not in value:
                errors.append(
                    ValidationErrorItem(
                        path=f"{path}.{req_key}",
                        code="missing_required",
                        message=f"missing required property {req_key!r}",
                    )
                )
        addl = schema.get("additionalProperties", True)
        for key, prop_val in value.items():
            sub_path = f"{path}.{key}"
            if key in props:
                _validate_node(prop_val, props[key], sub_path, errors)
            elif addl is False:
                errors.append(
                    ValidationErrorItem(
                        path=sub_path,
                        code="additional_property",
                        message=f"unexpected property {key!r} (additionalProperties is false)",
                    )
                )
            elif isinstance(addl, dict):
                _validate_node(prop_val, addl, sub_path, errors)

    # Combinators
    if isinstance(schema.get("allOf"), list):
        for branch in schema["allOf"]:
            if isinstance(branch, dict):
                _validate_node(value, branch, path, errors)

    if isinstance(schema.get("anyOf"), list):
        branches = [b for b in schema["anyOf"] if isinstance(b, dict)]
        if branches:
            branch_errors: list[list[ValidationErrorItem]] = []
            matched = False
            for branch in branches:
                sub_errs: list[ValidationErrorItem] = []
                _validate_node(value, branch, path, sub_errs)
                if not sub_errs:
                    matched = True
                    break
                branch_errors.append(sub_errs)
            if not matched:
                errors.append(
                    ValidationErrorItem(
                        path=path,
                        code="any_of_mismatch",
                        message=f"value did not match any of {len(branches)} allowed schema variants",
                    )
                )

    if isinstance(schema.get("oneOf"), list):
        branches = [b for b in schema["oneOf"] if isinstance(b, dict)]
        if branches:
            matches = 0
            for branch in branches:
                sub_errs = []
                _validate_node(value, branch, path, sub_errs)
                if not sub_errs:
                    matches += 1
            if matches != 1:
                errors.append(
                    ValidationErrorItem(
                        path=path,
                        code="one_of_mismatch",
                        message=f"value matched {matches} of {len(branches)} oneOf schema variants (expected exactly 1)",
                    )
                )


def validate_tool_call(
    tool_name: str,
    arguments: dict | str | None,
    tools: ToolCatalog | list[dict],
) -> ValidationResult:
    """Validate a tool call against the registered MCP/OpenAI/Anthropic tool catalog."""
    catalog = tools if isinstance(tools, ToolCatalog) else ToolCatalog(tools)
    name = str(tool_name or "").strip()
    if not name or name not in catalog:
        close = difflib.get_close_matches(name, catalog.names(), n=3, cutoff=0.5) if name else []
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        return ValidationResult(
            valid=False,
            tool_name=name,
            errors=(
                ValidationErrorItem(
                    path="$",
                    code="unknown_tool",
                    message=f"tool {name!r} is not in the registered catalog{hint}",
                ),
            ),
            normalized_args=None,
        )

    if arguments is None:
        parsed_args: Any = {}
    elif isinstance(arguments, str):
        stripped = arguments.strip()
        if not stripped:
            parsed_args = {}
        else:
            try:
                parsed_args = json.loads(stripped)
            except ValueError as e:
                return ValidationResult(
                    valid=False,
                    tool_name=name,
                    errors=(
                        ValidationErrorItem(
                            path="$",
                            code="invalid_json",
                            message=f"arguments string is not valid JSON: {e}",
                        ),
                    ),
                    normalized_args=None,
                )
    else:
        parsed_args = arguments

    schema = catalog.schema_of(name) or {"type": "object", "properties": {}}
    errors: list[ValidationErrorItem] = []
    _validate_node(parsed_args, schema, "$", errors)
    return ValidationResult(
        valid=len(errors) == 0,
        tool_name=name,
        errors=tuple(errors),
        normalized_args=parsed_args if not errors and isinstance(parsed_args, dict) else None,
    )


# ------------------------------------------------------------------------------------------------ ledger extraction
def _unwrap_mcp_payload(response: Any) -> tuple[str, Any, bool]:
    """Return `(literal_text, parsed_json_or_none, is_error)` from raw/MCP/JSON responses."""
    is_error = False
    raw = response
    if isinstance(raw, dict):
        if raw.get("isError") is True:
            is_error = True
        # Handle MCP result envelope: {"content": [{"type": "text", "text": "..."}], "isError": ...}
        if isinstance(raw.get("content"), list) and all(isinstance(x, dict) for x in raw["content"]):
            texts = [
                normalize_tool_result_text(item.get("text", ""))
                for item in raw["content"]
                if item.get("type") == "text" and isinstance(item.get("text"), str)
            ]
            if texts:
                joined = "\n".join(texts)
                return joined, _try_parse_json(joined), is_error
        text = json.dumps(raw, ensure_ascii=False)
        return text, raw, is_error

    text = strip_guard_intervention(normalize_tool_result_text(_content_to_text(raw)))
    parsed = _try_parse_json(text)
    if isinstance(parsed, dict) and parsed.get("isError") is True:
        is_error = True
    return text, parsed, is_error


def _try_parse_json(text: str) -> Any:
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[":
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def _short_args(args: dict, max_len: int = 96) -> str:
    if not args:
        return ""
    parts = []
    for k in sorted(args.keys()):
        v = args[k]
        if isinstance(v, str):
            val = v if len(v) <= 32 else v[:29] + "..."
            parts.append(f"{k}={val!r}")
        elif isinstance(v, (int, float, bool)) or v is None:
            parts.append(f"{k}={v}")
        elif isinstance(v, dict):
            if "from" in v:
                parts.append(f"{k}.from={v['from']!r}")
            else:
                parts.append(f"{k}={{...}}")
        elif isinstance(v, list):
            parts.append(f"{k}=[{len(v)} items]")
    joined = ", ".join(parts)
    return joined if len(joined) <= max_len else joined[: max_len - 3] + "..."


def _truncate(text: str, limit: int = 180) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _distill_describe(args: dict, data: dict) -> str:
    slug = data.get("slug") or args.get("slug") or "?"
    side = data.get("side") or args.get("side") or "staging"
    title = data.get("title") or (data.get("dashboard") or {}).get("title") or ""
    preview_v = data.get("previewVersion") or data.get("preview_version") or data.get("version")
    live_v = data.get("liveVersion") or data.get("live_version")

    header_parts = [f"app={slug} ({side})"]
    if title:
        header_parts.append(f"title={title!r}")
    if preview_v is not None:
        header_parts.append(f"preview=v{preview_v}")
    if live_v is not None:
        header_parts.append(f"live=v{live_v}")
    lines = [", ".join(header_parts)]

    tables = data.get("tables")
    if isinstance(tables, list):
        t_parts = []
        for t in tables[:8]:
            if isinstance(t, dict):
                tname = t.get("name") or t.get("table") or "?"
                cols = t.get("columns")
                t_parts.append(f"{tname}({len(cols)} cols)" if isinstance(cols, list) else str(tname))
            elif isinstance(t, str):
                t_parts.append(t)
        extra = f" +{len(tables) - 8} more" if len(tables) > 8 else ""
        lines.append(f"tables({len(tables)}): {', '.join(t_parts)}{extra}")

    views = data.get("views") or data.get("namedViews") or data.get("named_views")
    roles = data.get("roles") or data.get("businessRoles") or data.get("business_roles")
    meta_parts = []
    if isinstance(views, list):
        vnames = [v.get("name", "?") if isinstance(v, dict) else str(v) for v in views[:6]]
        v_extra = f" +{len(views) - 6}" if len(views) > 6 else ""
        meta_parts.append(f"views({len(views)}): {', '.join(vnames)}{v_extra}")
    if isinstance(roles, list):
        rnames = [r.get("id") or r.get("name") or "?" if isinstance(r, dict) else str(r) for r in roles[:6]]
        meta_parts.append(f"roles({len(roles)}): {', '.join(rnames)}")
    if meta_parts:
        lines.append("; ".join(meta_parts))
    elif isinstance(data.get("summary"), str) and len(lines) < 3:
        lines.append(_truncate(data["summary"], 160))
    return "\n".join(lines[:3])


def _distill_read(args: dict, data: dict) -> str:
    view = data.get("view") or args.get("view") or "?"
    role = args.get("asRole")
    rows = data.get("rows") if isinstance(data.get("rows"), list) else None
    row_count = len(rows) if rows is not None else data.get("rowCount", data.get("count", data.get("total")))
    cols = data.get("columns")
    if not isinstance(cols, list) and rows and isinstance(rows[0], dict):
        cols = list(rows[0].keys())

    head = f"view={view}"
    if role:
        head += f" asRole={role}"
    if row_count is not None:
        head += f" rows={row_count}"
    if data.get("truncated") or data.get("capped"):
        head += " (truncated)"
    lines = [head]
    if isinstance(cols, list) and cols:
        cnames = [c.get("name", str(c)) if isinstance(c, dict) else str(c) for c in cols[:10]]
        extra = f" +{len(cols) - 10}" if len(cols) > 10 else ""
        lines.append(f"columns: {', '.join(cnames)}{extra}")
    elif isinstance(data.get("summary"), str):
        lines.append(_truncate(data["summary"], 160))
    return "\n".join(lines[:3])


def _distill_query(args: dict, data: dict) -> str:
    defn = args.get("definition") if isinstance(args.get("definition"), dict) else {}
    table = data.get("from") or data.get("table") or defn.get("from") or "?"
    rows = data.get("rows") if isinstance(data.get("rows"), list) else None
    row_count = len(rows) if rows is not None else data.get("rowCount", data.get("count"))
    cols = data.get("columns")
    if not isinstance(cols, list) and rows and isinstance(rows[0], dict):
        cols = list(rows[0].keys())

    head = f"from={table}"
    if row_count is not None:
        head += f" rows={row_count}"
    if isinstance(cols, list) and cols:
        cnames = [c.get("name", str(c)) if isinstance(c, dict) else str(c) for c in cols[:8]]
        head += f" cols=[{', '.join(cnames)}]"
    lines = [head]
    if rows and len(rows) == 1 and isinstance(rows[0], dict):
        lines.append(f"sample: {_truncate(canonical_json_dumps(rows[0]), 160)}")
    elif isinstance(data.get("summary"), str):
        lines.append(_truncate(data["summary"], 160))
    return "\n".join(lines[:3])


def _distill_docs_search(args: dict, data: dict) -> str:
    mode = data.get("mode") or args.get("mode") or "howto"
    query = args.get("query") or ""
    results = data.get("results") if isinstance(data.get("results"), list) else []
    q_short = _truncate(query, 64)
    lines = [f"mode={mode} query={q_short!r} hits={len(results)}"]
    if results:
        uris = []
        for item in results[:4]:
            if isinstance(item, dict):
                uri = item.get("uri") or item.get("id") or ""
                title = item.get("title") or ""
                if uri:
                    uris.append(f"{uri} ({title})" if title and len(uris) < 2 else uri)
        if uris:
            lines.append("top_uris: " + "; ".join(uris))
    elif isinstance(data.get("summary"), str):
        lines.append(_truncate(data["summary"], 160))
    return "\n".join(lines[:3])


def _distill_build_status(args: dict, data: dict) -> str:
    build = data.get("build") if isinstance(data.get("build"), dict) else data
    build_id = build.get("buildId") or build.get("id") or args.get("buildId") or "latest"
    status = build.get("status") or build.get("state") or "unknown"
    commit = str(build.get("commit") or build.get("sha") or "")[:10]
    stack = build.get("stack") or ""
    preview_v = build.get("previewVersion") or build.get("preview_version") or build.get("version")
    dur = build.get("durationMs") or build.get("duration_ms") or build.get("durationS")

    parts = [f"build={build_id}", f"status={status}"]
    if commit:
        parts.append(f"commit={commit}")
    if stack:
        parts.append(f"stack={stack}")
    if preview_v is not None:
        parts.append(f"preview=v{preview_v}")
    if dur is not None:
        parts.append(f"dur={dur}")
    lines = [", ".join(parts)]

    reason = build.get("reason") or build.get("error") or data.get("reason") or data.get("error")
    if reason:
        lines.append(f"reason: {_truncate(str(reason), 160)}")
    logs = build.get("logs") or build.get("logLines") or build.get("log_lines")
    if status in ("failed", "timed_out", "error") and isinstance(logs, list):
        tail = [str(ln).strip() for ln in logs if str(ln).strip()][-2:]
        if tail:
            lines.append("log_tail: " + _truncate(" | ".join(tail), 160))
    elif isinstance(data.get("summary"), str) and len(lines) < 2:
        lines.append(_truncate(data["summary"], 160))
    return "\n".join(lines[:3])


def _detect_error(parsed: Any, text: str, is_error: bool) -> tuple[bool, str]:
    if is_error:
        return True, _truncate(text, 160)
    if isinstance(parsed, dict):
        if parsed.get("ok") is False or parsed.get("error") or parsed.get("refused"):
            err = parsed.get("error") or parsed.get("reason") or parsed.get("message") or parsed.get("summary") or text
            code = parsed.get("code") or parsed.get("reasonCode")
            prefix = f"{code}: " if code else ""
            return True, _truncate(prefix + str(err), 160)
    return False, ""


def extract_ledger_entry(
    tool_name: str,
    args: dict | str | None,
    response: Any,
) -> ToolLedgerEntry:
    """Distill a verbose MCP/coding tool response into a concise 1-3 line Block-2 ledger record."""
    norm_args = _normalize_args(args)
    canon_args = canonical_json_dumps(norm_args)
    args_digest = sha256_text(canon_args)[:12]
    args_summary = _short_args(norm_args)

    text, parsed, is_err = _unwrap_mcp_payload(response)
    failed, err_msg = _detect_error(parsed, text, is_err)
    if failed:
        return ToolLedgerEntry(
            tool_name=tool_name,
            args_digest=args_digest,
            args_summary=args_summary,
            outcome=f"error: {err_msg}",
            status="error",
            call_count=1,
        )

    outcome = ""
    if isinstance(parsed, dict):
        if tool_name == "workspace_describe":
            outcome = _distill_describe(norm_args, parsed)
        elif tool_name == "workspace_read":
            outcome = _distill_read(norm_args, parsed)
        elif tool_name == "workspace_query":
            outcome = _distill_query(norm_args, parsed)
        elif tool_name == "workspace_docs_search":
            outcome = _distill_docs_search(norm_args, parsed)
        elif tool_name == "workspace_build_status":
            outcome = _distill_build_status(norm_args, parsed)
        else:
            if isinstance(parsed.get("summary"), str):
                outcome = _truncate(parsed["summary"], 180)
            else:
                kv = []
                for k in sorted(parsed.keys())[:6]:
                    v = parsed[k]
                    if isinstance(v, list):
                        kv.append(f"{k}=[{len(v)} items]")
                    elif isinstance(v, dict):
                        kv.append(f"{k}={{...}}")
                    else:
                        kv.append(f"{k}={v!r}")
                outcome = _truncate(", ".join(kv), 180)
    elif isinstance(parsed, list):
        outcome = f"list({len(parsed)} items)"
    else:
        n_lines = text.count("\n") + (1 if text else 0)
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        outcome = f"{len(text)} chars ({n_lines} lines): {_truncate(first_line, 120)}" if first_line else "(empty)"

    return ToolLedgerEntry(
        tool_name=tool_name,
        args_digest=args_digest,
        args_summary=args_summary,
        outcome=outcome,
        status="ok",
        call_count=1,
    )


# ------------------------------------------------------------------------------------------------ runtime guard facade
@dataclass(frozen=True)
class GuardProcessResult:
    messages: list[dict]
    results_normalized: int
    duplicates_intercepted: int
    decisions: tuple[DuplicateCallDecision, ...]


class MCPGuard:
    """Thread-safe runtime facade wiring normalization, duplicate-call breaking, and stats."""

    def __init__(self, *, max_repeats: int = 2):
        self.tracker = DuplicateCallTracker(max_repeats=max_repeats)
        self._lock = threading.Lock()
        self._requests_processed = 0
        self._canonical_tools_applied = 0
        self._last_tools_fingerprint: str | None = None
        self._last_tools_count = 0
        self._results_normalized = 0
        self._duplicates_intercepted = 0
        self._schema_validations = 0
        self._schema_failures = 0

    def record_canonical_tools(self, fingerprint: str, tool_count: int) -> None:
        with self._lock:
            self._canonical_tools_applied += 1
            self._last_tools_fingerprint = fingerprint
            self._last_tools_count = tool_count

    def process_messages(
        self,
        messages: list[dict],
        *,
        session_id: str | None = None,
    ) -> GuardProcessResult:
        """Normalize literal tool-result text and annotate duplicate-identical tool call loops."""
        # C-27: Copy-on-write shallow copy of only mutated tool messages (avoids 2x deepcopies per request).
        out = list(messages)
        normalized_count = 0
        for idx, msg in enumerate(out):
            if msg.get("role") == "tool" and "content" in msg:
                new_content, changed = normalize_tool_result_content(msg["content"])
                if changed:
                    out[idx] = {**msg, "content": new_content}
                    normalized_count += 1

        scan = self.tracker.scan_messages(out, session_id=session_id, annotate=True)
        with self._lock:
            self._requests_processed += 1
            self._results_normalized += normalized_count
            self._duplicates_intercepted += scan.triggered_count

        return GuardProcessResult(
            messages=scan.messages,
            results_normalized=normalized_count,
            duplicates_intercepted=scan.triggered_count,
            decisions=scan.decisions,
        )

    def validate_call(
        self,
        tool_name: str,
        arguments: dict | str | None,
        tools: ToolCatalog | list[dict],
    ) -> ValidationResult:
        res = validate_tool_call(tool_name, arguments, tools)
        with self._lock:
            self._schema_validations += 1
            if not res.valid:
                self._schema_failures += 1
        return res

    def stats(self) -> dict:
        with self._lock:
            return {
                "requests_processed": self._requests_processed,
                "canonical_tools_applied": self._canonical_tools_applied,
                "last_tools_fingerprint": self._last_tools_fingerprint,
                "last_tools_count": self._last_tools_count,
                "results_normalized": self._results_normalized,
                "duplicates_intercepted": self._duplicates_intercepted,
                "schema_validations": self._schema_validations,
                "schema_failures": self._schema_failures,
                "tracker": self.tracker.stats(),
            }
