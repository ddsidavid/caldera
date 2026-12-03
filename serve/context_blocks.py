"""4-Block Immutable-Prefix Context Manager for Caldera App Builder / coding sessions.

Separates prompt context into four ordered blocks so concurrent sessions and multi-turn
agent loops maximize GPU KV prefix cache reuse across 57.6K-74K shared MCP tool prefixes,
32K-64K normal active working sets, and 150K-256K burst capacity:

  * Block 0 (Global Immutable Prefix): canonically-sorted MCP tool schemas + optional
    pinned developer reference text. Tool-list or schema-key reordering never invalidates
    the KV prefix cache.
  * Block 1 (Project / Repo Anchor): stable read-only project/schema anchor positioned
    strictly after Block 0.
  * Block 2 (Compact Working-State Summary, ~8% budget): deterministic structured summary
    (`TaskSummaryBlock`) that renders byte-stably and is mutated ONLY at explicit
    compaction boundaries, never on every turn.
  * Block 3 (Volatile Active Turn Tail): active conversation turns, with helpers for
    pruning superseded stale tool outputs (e.g. older `workspace_describe` or duplicate
    file reads), detecting compaction thresholds, and computing exact Block-0/Block-1
    prefix boundaries for `--prompt-cache` checkpointing.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable


BLOCK1_HEADER = "[BLOCK 1: PROJECT ANCHOR]"
BLOCK1_FOOTER = "[/BLOCK 1]"
BLOCK2_PREFIX = "[BLOCK 2: WORKING-STATE SUMMARY"
BLOCK2_FOOTER = "[/BLOCK 2]"
_SENTINEL_USER_CONTENT = "__CALDERA_BLOCK0_BOUNDARY_SENTINEL__"

# Tools whose later invocation for the same target supersedes an earlier snapshot.
DEFAULT_SNAPSHOT_TOOLS = frozenset({
    "workspace_describe",
    "workspace_list",
    "workspace_list_deleted_apps",
    "workspace_build_status",
})

# Read-only file/document/view tools whose identical (or full-file) earlier reads can be pruned.
DEFAULT_FILE_READ_TOOLS = frozenset({
    "read_file",
    "view_file",
    "open_file",
    "get_file",
    "fs_read",
    "cat",
    "resources/read",
    "workspace_docs_read",
    "workspace_read",
    "workspace_docs_search",
})


# ------------------------------------------------------------------------------------------------ canonicalization
def tool_name_of(tool: Any) -> str:
    """Extract a tool's name across OpenAI, Anthropic, MCP, and template shapes."""
    if not isinstance(tool, dict):
        return ""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        return str(tool["function"].get("name") or "")
    return str(tool.get("name") or "")


_CANONICAL_KEY_PRIORITY: dict[str, int] = {
    "type": 0,
    "name": 1,
    "description": 2,
    "parameters": 3,
    "input_schema": 3,
    "inputSchema": 3,
    "function": 4,
    "properties": 5,
    "items": 6,
    "enum": 7,
    "required": 8,
    "additionalProperties": 9,
}


def _canonical_key_sort(k: Any) -> tuple[int, str]:
    ks = str(k)
    return (_CANONICAL_KEY_PRIORITY.get(ks, 100), ks)


def canonicalize_schema(value: Any, *, _in_properties: bool = False) -> Any:
    """Recursively copy `value` with deterministic canonical dict key order.

    Uses standard OpenAI/JSON-Schema keyword ordering (`type`, `name`, `description`,
    `parameters`, `properties`, `items`, `enum`, `required`, then lexicographical) so
    canonicalized schemas remain 100% permutation-invariant for KV-prefix caching AND
    stay in-distribution for tool-calling models and constrained grammars.
    List order is preserved verbatim so JSON Schema semantics (`enum`, `oneOf`, `anyOf`,
    `allOf`, `items`, etc.) are never altered.
    """
    if isinstance(value, dict):
        keys = sorted(value.keys(), key=str if _in_properties else _canonical_key_sort)
        return {
            k: canonicalize_schema(value[k], _in_properties=(not _in_properties and k == "properties"))
            for k in keys
        }
    if isinstance(value, list):
        return [canonicalize_schema(item) for item in value]
    return value


def canonical_json_dumps(value: Any) -> str:
    """Compact deterministic UTF-8 JSON serialization with canonical keys."""
    return json.dumps(canonicalize_schema(value), ensure_ascii=False, separators=(",", ":"), sort_keys=False)


def sha256_text(text: str) -> str:
    """Lowercase 64-char SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CanonicalTools:
    """Canonically ordered tool catalog with deterministic JSON and SHA-256 fingerprint."""
    tools: list[dict]
    canonical_json: str
    fingerprint: str


def canonicalize_tools(tools: list[dict] | None) -> CanonicalTools:
    """Sort tools by name and recursively canonicalize nested schema dicts.

    Guarantees that any permutation of the tool list or of dict keys inside tool schemas
    produces byte-identical Python dicts, deterministic JSON, and an identical SHA-256
    fingerprint while keeping standard OpenAI/JSON-Schema field ordering.
    """
    if not tools:
        raw = "[]"
        return CanonicalTools(tools=[], canonical_json=raw, fingerprint=sha256_text(raw))

    keyed: list[tuple[str, str, dict]] = []
    for tool in tools:
        canon = canonicalize_schema(tool)
        item_json = json.dumps(canon, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
        keyed.append((tool_name_of(canon), item_json, canon))

    keyed.sort(key=lambda entry: (entry[0], entry[1]))
    ordered = [entry[2] for entry in keyed]
    full_json = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    return CanonicalTools(tools=ordered, canonical_json=full_json, fingerprint=sha256_text(full_json))


def normalize_mcp_tool(tool: dict, *, style: str = "template") -> dict:
    """Convert an MCP / OpenAI / Anthropic tool object into a uniform schema shape.

    Supported styles:
      * "template": `{"name", "description", "parameters"}` (Caldera Jinja chat template shape)
      * "openai":   `{"type": "function", "function": {"name", "description", "parameters"}}`
      * "anthropic": `{"name", "description", "input_schema"}`
      * "mcp":      `{"name", "description", "inputSchema", ...}`
    """
    fn = tool.get("function", tool) if tool.get("type") == "function" and isinstance(tool.get("function"), dict) else tool
    name = str(fn.get("name") or "")
    description = str(fn.get("description") or "")
    schema = fn.get("parameters")
    if schema is None:
        schema = fn.get("inputSchema")
    if schema is None:
        schema = fn.get("input_schema")
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}

    if style == "openai":
        out: dict[str, Any] = {
            "type": "function",
            "function": {"name": name, "description": description, "parameters": schema},
        }
    elif style == "anthropic":
        out = {"name": name, "description": description, "input_schema": schema}
    elif style == "mcp":
        out = {"name": name, "description": description, "inputSchema": schema}
        if "annotations" in fn:
            out["annotations"] = fn["annotations"]
    elif style == "template":
        out = {"name": name, "description": description, "parameters": schema}
    else:
        raise ValueError(f"unknown tool style {style!r}")
    return canonicalize_schema(out)


# ------------------------------------------------------------------------------------------------ token estimation
def estimate_text_tokens(text: str, tokenizer=None) -> int:
    """Estimate token count for a string using `tokenizer` if provided, else ~4 chars/token."""
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, parse_special=True))
    return max(1, (len(text) + 3) // 4)


def estimate_messages_tokens(messages: list[dict], tokenizer=None) -> int:
    """Estimate token count for a list of chat messages (including lightweight role overhead)."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            text = content
        elif content is None:
            text = ""
        else:
            text = canonical_json_dumps(content)
        total += 4 + estimate_text_tokens(text, tokenizer)
        if msg.get("reasoning_content"):
            total += estimate_text_tokens(str(msg["reasoning_content"]), tokenizer)
        if msg.get("tool_calls"):
            total += estimate_text_tokens(canonical_json_dumps(msg["tool_calls"]), tokenizer)
    return total


# ------------------------------------------------------------------------------------------------ Block 0
@dataclass(frozen=True)
class Block0Prefix:
    """Block 0: Global Immutable Prefix (canonical MCP tool schemas + pinned developer text)."""
    tools: tuple[dict, ...]
    tools_json: str
    tools_fingerprint: str
    system_instructions: str = ""
    developer_reference: str = ""
    fingerprint: str = ""

    @classmethod
    def build(
        cls,
        tools: list[dict] | None = None,
        *,
        system_instructions: str = "",
        developer_reference: str = "",
    ) -> "Block0Prefix":
        canon = canonicalize_tools(tools)
        sys_text = system_instructions.strip()
        ref_text = developer_reference.strip()
        combined = _join_nonempty([sys_text, ref_text], "\n\n")
        fp = sha256_text(f"{canon.fingerprint}\0{combined}")
        return cls(
            tools=tuple(canon.tools),
            tools_json=canon.canonical_json,
            tools_fingerprint=canon.fingerprint,
            system_instructions=sys_text,
            developer_reference=ref_text,
            fingerprint=fp,
        )

    def tools_list(self) -> list[dict]:
        """Return a fresh list copy of canonical tools."""
        return [copy.deepcopy(t) for t in self.tools]

    def render_system_text(self) -> str:
        """Byte-stable system text for Block 0."""
        return _join_nonempty([self.system_instructions, self.developer_reference], "\n\n")

    def to_messages(self) -> list[dict]:
        """Leading system message for Block 0, or empty list if Block 0 is tools-only."""
        text = self.render_system_text()
        return [{"role": "system", "content": text}] if text else []


# ------------------------------------------------------------------------------------------------ Block 1
@dataclass(frozen=True)
class Block1Anchor:
    """Block 1: Stable read-only project/schema anchor positioned strictly after Block 0."""
    project_id: str = ""
    schema_summary: str = ""
    repo_layout: str = ""
    extra_sections: tuple[tuple[str, str], ...] = ()
    role: str = "user"
    fingerprint: str = ""

    @classmethod
    def build(
        cls,
        *,
        project_id: str = "",
        schema_summary: str = "",
        repo_layout: str = "",
        extra_sections: dict[str, str] | list[tuple[str, str]] | None = None,
        role: str = "user",
    ) -> "Block1Anchor":
        items: list[tuple[str, str]] = []
        if isinstance(extra_sections, dict):
            for k in sorted(extra_sections.keys()):
                v = str(extra_sections[k]).strip()
                if v:
                    items.append((str(k).strip(), v))
        elif extra_sections:
            for k, v in sorted(extra_sections, key=lambda pair: str(pair[0])):
                val = str(v).strip()
                if val:
                    items.append((str(k).strip(), val))
        draft = cls(
            project_id=project_id.strip(),
            schema_summary=schema_summary.strip(),
            repo_layout=repo_layout.strip(),
            extra_sections=tuple(items),
            role=role,
            fingerprint="",
        )
        rendered = draft.render()
        return cls(
            project_id=draft.project_id,
            schema_summary=draft.schema_summary,
            repo_layout=draft.repo_layout,
            extra_sections=draft.extra_sections,
            role=draft.role,
            fingerprint=sha256_text(rendered) if rendered else "",
        )

    def is_empty(self) -> bool:
        return not (self.project_id or self.schema_summary or self.repo_layout or self.extra_sections)

    def render(self) -> str:
        """Byte-stable rendering of the project anchor."""
        if self.is_empty():
            return ""
        lines = [BLOCK1_HEADER]
        if self.project_id:
            lines.append(f"project: {self.project_id}")
        if self.schema_summary:
            lines.append("schema:")
            lines.append(self.schema_summary)
        if self.repo_layout:
            lines.append("repo_layout:")
            lines.append(self.repo_layout)
        for title, body in self.extra_sections:
            lines.append(f"{title}:")
            lines.append(body)
        lines.append(BLOCK1_FOOTER)
        return "\n".join(lines)

    def to_messages(self) -> list[dict]:
        text = self.render()
        return [{"role": self.role, "content": text}] if text else []


# ------------------------------------------------------------------------------------------------ Block 2
@dataclass(frozen=True)
class TouchedFile:
    """File touched during the session with optional symbol and line anchors."""
    path: str
    symbols: tuple[str, ...] = ()
    lines: str = ""
    note: str = ""

    @classmethod
    def coerce(cls, value: "TouchedFile | dict | str") -> "TouchedFile":
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(path=value.strip())
        if isinstance(value, dict):
            raw_syms = value.get("symbols") or ()
            if isinstance(raw_syms, str):
                raw_syms = (raw_syms,)
            syms = tuple(sorted({str(s).strip() for s in raw_syms if str(s).strip()}))
            return cls(
                path=str(value.get("path") or "").strip(),
                symbols=syms,
                lines=str(value.get("lines") or "").strip(),
                note=str(value.get("note") or "").strip(),
            )
        raise TypeError(f"unsupported TouchedFile value: {type(value).__name__}")

    def format_line(self) -> str:
        parts = [self.path]
        if self.lines:
            parts.append(f"[{self.lines}]")
        if self.symbols:
            parts.append(f"({', '.join(sorted(set(self.symbols)))})")
        line = " ".join(parts)
        if self.note:
            line += f" -- {self.note}"
        return f"- {line}"

    def to_dict(self) -> dict:
        return {"path": self.path, "symbols": list(self.symbols), "lines": self.lines, "note": self.note}


@dataclass(frozen=True)
class ToolLedgerEntry:
    """Deduplicated record of a prior MCP/coding tool call and its distilled outcome."""
    tool_name: str
    args_digest: str
    args_summary: str
    outcome: str
    status: str = "ok"
    call_count: int = 1

    @property
    def dedup_key(self) -> tuple[str, str]:
        return (self.tool_name, self.args_digest)

    def format_line(self) -> str:
        count_tag = f" x{self.call_count}" if self.call_count > 1 else ""
        head = f"- [{self.status}{count_tag}] {self.tool_name}({self.args_summary}):"
        outcome_lines = [ln.strip() for ln in self.outcome.splitlines() if ln.strip()]
        if not outcome_lines:
            return f"{head} (empty)"
        if len(outcome_lines) == 1:
            return f"{head} {outcome_lines[0]}"
        body = "\n".join(f"  {ln}" for ln in outcome_lines[:3])
        return f"{head}\n{body}"

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "args_digest": self.args_digest,
            "args_summary": self.args_summary,
            "outcome": self.outcome,
            "status": self.status,
            "call_count": self.call_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ToolLedgerEntry":
        return cls(
            tool_name=str(data.get("tool_name") or ""),
            args_digest=str(data.get("args_digest") or ""),
            args_summary=str(data.get("args_summary") or ""),
            outcome=str(data.get("outcome") or ""),
            status=str(data.get("status") or "ok"),
            call_count=max(1, int(data.get("call_count") or 1)),
        )


@dataclass
class TaskSummaryBlock:
    """Block 2: Structured deterministic working-state summary (~8% context budget).

    Designed to be rendered byte-stably and updated ONLY at compaction boundaries so
    turns between compactions preserve the entire Block-0 + Block-1 + Block-2 KV prefix.
    """
    goal: str = ""
    acceptance_criteria: list[str] = field(default_factory=list)
    touched_files: list[TouchedFile] = field(default_factory=list)
    tool_ledger: list[ToolLedgerEntry] = field(default_factory=list)
    open_errors: list[str] = field(default_factory=list)
    next_step: str = ""
    revision: int = 0

    def is_empty(self) -> bool:
        return not (
            self.goal.strip()
            or self.acceptance_criteria
            or self.touched_files
            or self.tool_ledger
            or self.open_errors
            or self.next_step.strip()
        )

    def clone(self) -> "TaskSummaryBlock":
        return TaskSummaryBlock(
            goal=self.goal,
            acceptance_criteria=list(self.acceptance_criteria),
            touched_files=[TouchedFile.coerce(tf) for tf in self.touched_files],
            tool_ledger=list(self.tool_ledger),
            open_errors=list(self.open_errors),
            next_step=self.next_step,
            revision=self.revision,
        )

    def add_touched_file(
        self,
        path: str,
        *,
        symbols: tuple[str, ...] | list[str] = (),
        lines: str = "",
        note: str = "",
    ) -> None:
        """Record or merge a touched file anchor by canonical path."""
        clean_path = path.strip()
        if not clean_path:
            return
        new_syms = tuple(sorted({str(s).strip() for s in symbols if str(s).strip()}))
        for idx, existing in enumerate(self.touched_files):
            tf = TouchedFile.coerce(existing)
            if tf.path == clean_path:
                merged_syms = tuple(sorted(set(tf.symbols) | set(new_syms)))
                self.touched_files[idx] = TouchedFile(
                    path=clean_path,
                    symbols=merged_syms,
                    lines=lines.strip() or tf.lines,
                    note=note.strip() or tf.note,
                )
                return
        self.touched_files.append(
            TouchedFile(path=clean_path, symbols=new_syms, lines=lines.strip(), note=note.strip())
        )

    def add_ledger_entry(self, entry: ToolLedgerEntry) -> None:
        """Insert or deduplicate a tool-ledger record by `(tool_name, args_digest)`."""
        for idx, existing in enumerate(self.tool_ledger):
            if existing.dedup_key == entry.dedup_key:
                self.tool_ledger[idx] = ToolLedgerEntry(
                    tool_name=entry.tool_name,
                    args_digest=entry.args_digest,
                    args_summary=entry.args_summary or existing.args_summary,
                    outcome=entry.outcome or existing.outcome,
                    status=entry.status,
                    call_count=existing.call_count + max(1, entry.call_count),
                )
                return
        self.tool_ledger.append(entry)

    def add_error(self, error: str) -> None:
        text = error.strip()
        if text and text not in self.open_errors:
            self.open_errors.append(text)

    def resolve_error(self, error_substring: str) -> None:
        needle = error_substring.strip()
        if not needle:
            return
        self.open_errors = [e for e in self.open_errors if needle not in e]

    def _deduped_ledger(self) -> list[ToolLedgerEntry]:
        merged: list[ToolLedgerEntry] = []
        by_key: dict[tuple[str, str], int] = {}
        for entry in self.tool_ledger:
            key = entry.dedup_key
            if key in by_key:
                i = by_key[key]
                prev = merged[i]
                merged[i] = ToolLedgerEntry(
                    tool_name=entry.tool_name,
                    args_digest=entry.args_digest,
                    args_summary=entry.args_summary or prev.args_summary,
                    outcome=entry.outcome or prev.outcome,
                    status=entry.status,
                    call_count=prev.call_count + max(1, entry.call_count),
                )
            else:
                by_key[key] = len(merged)
                merged.append(entry)
        return merged

    def _deduped_files(self) -> list[TouchedFile]:
        by_path: dict[str, TouchedFile] = {}
        for raw in self.touched_files:
            tf = TouchedFile.coerce(raw)
            if not tf.path:
                continue
            prev = by_path.get(tf.path)
            if prev is None:
                by_path[tf.path] = tf
            else:
                by_path[tf.path] = TouchedFile(
                    path=tf.path,
                    symbols=tuple(sorted(set(prev.symbols) | set(tf.symbols))),
                    lines=tf.lines or prev.lines,
                    note=tf.note or prev.note,
                )
        return [by_path[p] for p in sorted(by_path.keys())]

    def _render_with_ledger(self, ledger: list[ToolLedgerEntry], omitted_ledger: int = 0) -> str:
        lines = [f"{BLOCK2_PREFIX} rev={self.revision}]"]
        if self.goal.strip():
            lines.append(f"goal: {self.goal.strip()}")
        criteria = _dedup_preserve([c.strip() for c in self.acceptance_criteria if c and c.strip()])
        if criteria:
            lines.append("acceptance_criteria:")
            lines.extend(f"- {c}" for c in criteria)
        files = self._deduped_files()
        if files:
            lines.append("touched_files:")
            lines.extend(tf.format_line() for tf in files)
        if ledger or omitted_ledger:
            lines.append("tool_ledger:")
            if omitted_ledger:
                lines.append(f"- ... ({omitted_ledger} earlier ledger entries compacted)")
            lines.extend(entry.format_line() for entry in ledger)
        errors = _dedup_preserve([e.strip() for e in self.open_errors if e and e.strip()])
        if errors:
            lines.append("open_errors:")
            lines.extend(f"- {e}" for e in errors)
        if self.next_step.strip():
            lines.append(f"next_step: {self.next_step.strip()}")
        lines.append(BLOCK2_FOOTER)
        return "\n".join(lines)

    def render(self, max_chars: int | None = None) -> str:
        """Render the summary byte-stably, optionally enforcing a character budget."""
        if self.is_empty():
            return ""
        ledger = self._deduped_ledger()
        rendered = self._render_with_ledger(ledger)
        if max_chars is None or len(rendered) <= max_chars:
            return rendered

        # Trim oldest tool_ledger entries first while preserving goal, errors, and next_step.
        omitted = 0
        kept = list(ledger)
        while kept and len(rendered) > max_chars:
            kept.pop(0)
            omitted += 1
            rendered = self._render_with_ledger(kept, omitted_ledger=omitted)

        if len(rendered) <= max_chars:
            return rendered

        # Hard budget guard if even non-ledger fields exceed max_chars.
        footer = f"\n...\n{BLOCK2_FOOTER}"
        if max_chars <= len(footer):
            return rendered[:max_chars]
        return rendered[: max_chars - len(footer)].rstrip() + footer

    def fingerprint(self, max_chars: int | None = None) -> str:
        rendered = self.render(max_chars=max_chars)
        return sha256_text(rendered) if rendered else ""

    def to_dict(self) -> dict:
        return {
            "goal": self.goal,
            "acceptance_criteria": list(self.acceptance_criteria),
            "touched_files": [TouchedFile.coerce(tf).to_dict() for tf in self.touched_files],
            "tool_ledger": [entry.to_dict() for entry in self._deduped_ledger()],
            "open_errors": list(self.open_errors),
            "next_step": self.next_step,
            "revision": self.revision,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TaskSummaryBlock":
        return cls(
            goal=str(data.get("goal") or ""),
            acceptance_criteria=[str(x) for x in data.get("acceptance_criteria") or []],
            touched_files=[TouchedFile.coerce(x) for x in data.get("touched_files") or []],
            tool_ledger=[ToolLedgerEntry.from_dict(x) for x in data.get("tool_ledger") or []],
            open_errors=[str(x) for x in data.get("open_errors") or []],
            next_step=str(data.get("next_step") or ""),
            revision=int(data.get("revision") or 0),
        )


# ------------------------------------------------------------------------------------------------ Block 3 pruning
@dataclass(frozen=True)
class ToolCallSpan:
    """Paired assistant tool call and its corresponding tool-result message index."""
    assistant_index: int
    call_index: int
    tool_index: int
    tool_name: str
    arguments: dict
    call_id: str | None = None


def _parse_call_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except ValueError:
            return {"_raw": raw}
    return {}


def pair_tool_calls(messages: list[dict]) -> list[ToolCallSpan]:
    """Pair assistant `tool_calls` with their following `role == 'tool'` result messages.

    Supports both OpenAI-style `id`/`tool_call_id` matching and Caldera normalized
    positional matching (where `_order_chat_tool_results` already dropped call IDs).
    """
    spans: list[ToolCallSpan] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            i += 1
            continue
        calls = msg.get("tool_calls") or []
        if not isinstance(calls, list):
            i += 1
            continue
        j = i + 1
        while j < n and messages[j].get("role") == "tool":
            j += 1
        tool_indices = list(range(i + 1, j))
        if not tool_indices:
            i = j
            continue

        by_id: dict[str, tuple[int, dict]] = {}
        for c_idx, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            cid = call.get("id") or call.get("_call_id")
            if isinstance(cid, str) and cid:
                by_id[cid] = (c_idx, call)

        for pos, t_idx in enumerate(tool_indices):
            t_msg = messages[t_idx]
            tcid = t_msg.get("tool_call_id") or t_msg.get("_call_id")
            matched: tuple[int, dict] | None = None
            if isinstance(tcid, str) and tcid in by_id:
                matched = by_id[tcid]
            elif pos < len(calls) and isinstance(calls[pos], dict):
                matched = (pos, calls[pos])
            if matched is None:
                continue
            c_idx, call = matched
            fn = call.get("function", call) if isinstance(call.get("function"), dict) else call
            name = str(fn.get("name") or "")
            args = _parse_call_args(fn.get("arguments"))
            spans.append(
                ToolCallSpan(
                    assistant_index=i,
                    call_index=c_idx,
                    tool_index=t_idx,
                    tool_name=name,
                    arguments=args,
                    call_id=tcid if isinstance(tcid, str) else None,
                )
            )
        i = j
    return spans


def _supersede_key(
    tool_name: str,
    args: dict,
    snapshot_tools: frozenset[str],
    file_read_tools: frozenset[str],
) -> tuple[str, str] | None:
    """Return `(key, short_label)` if a later call with the same key supersedes an earlier output."""
    if tool_name in snapshot_tools:
        if tool_name == "workspace_describe":
            slug = str(args.get("slug") or "")
            side = str(args.get("side") or "staging")
            return (f"{tool_name}:{slug}:{side}", f'{tool_name}(slug="{slug}", side="{side}")')
        if tool_name == "workspace_build_status":
            slug = str(args.get("slug") or "")
            build_id = str(args.get("buildId") or "__latest__")
            side = str(args.get("side") or "staging")
            return (f"{tool_name}:{slug}:{build_id}:{side}", f'{tool_name}(slug="{slug}", buildId="{build_id}")')
        canon = canonical_json_dumps(args)
        return (f"{tool_name}:{canon}", f"{tool_name}({canon})")

    if tool_name in file_read_tools:
        # Preserve distinct line/byte ranges; only supersede identical target+slice reads.
        canon = canonical_json_dumps(args)
        target = (
            args.get("path")
            or args.get("file_path")
            or args.get("file")
            or args.get("uri")
            or args.get("view")
            or args.get("query")
            or ""
        )
        label = f'{tool_name}("{target}")' if target else f"{tool_name}({canon[:64]})"
        return (f"{tool_name}:{canon}", label)

    return None


@dataclass(frozen=True)
class PruneResult:
    """Outcome of pruning superseded tool outputs from Block 3."""
    messages: list[dict]
    pruned_count: int
    chars_saved: int
    pruned_indices: tuple[int, ...]


def prune_stale_tool_outputs(
    messages: list[dict],
    *,
    keep_recent_turns: int = 1,
    snapshot_tools: frozenset[str] = DEFAULT_SNAPSHOT_TOOLS,
    file_read_tools: frozenset[str] = DEFAULT_FILE_READ_TOOLS,
) -> PruneResult:
    """Replace superseded `workspace_describe` and duplicate file-read tool outputs with tombstones.

    Never deletes `role == 'tool'` messages (preserving assistant/tool structural pairing).
    Only older tool outputs that are superseded by a later call with the same target key
    are replaced, and the most recent `keep_recent_turns` assistant-tool turns remain intact.
    Input messages are never mutated in place.
    """
    if not messages:
        return PruneResult(messages=[], pruned_count=0, chars_saved=0, pruned_indices=())

    spans = pair_tool_calls(messages)
    if len(spans) < 2:
        return PruneResult(messages=[copy.deepcopy(m) for m in messages], pruned_count=0, chars_saved=0, pruned_indices=())

    # Identify distinct assistant turns that own tool calls so keep_recent_turns counts turns.
    assistant_turns = sorted({s.assistant_index for s in spans})
    protected_assistants = (
        set(assistant_turns[-keep_recent_turns:]) if keep_recent_turns > 0 else set()
    )

    latest_by_key: dict[str, int] = {}
    span_keys: dict[int, tuple[str, str]] = {}
    for span in spans:
        sk = _supersede_key(span.tool_name, span.arguments, snapshot_tools, file_read_tools)
        if sk is not None:
            key, label = sk
            span_keys[span.tool_index] = (key, label)
            latest_by_key[key] = span.tool_index

    out = [copy.deepcopy(m) for m in messages]
    pruned_indices: list[int] = []
    chars_saved = 0

    for span in spans:
        if span.assistant_index in protected_assistants:
            continue
        sk = span_keys.get(span.tool_index)
        if sk is None:
            continue
        key, label = sk
        newer_idx = latest_by_key.get(key)
        if newer_idx is None or newer_idx <= span.tool_index:
            continue
        old_content = out[span.tool_index].get("content")
        old_text = old_content if isinstance(old_content, str) else canonical_json_dumps(old_content)
        tombstone = f"[pruned superseded output: {label}; newer result at message #{newer_idx}]"
        if len(tombstone) >= len(old_text):
            continue
        out[span.tool_index]["content"] = tombstone
        pruned_indices.append(span.tool_index)
        chars_saved += len(old_text) - len(tombstone)

    return PruneResult(
        messages=out,
        pruned_count=len(pruned_indices),
        chars_saved=chars_saved,
        pruned_indices=tuple(pruned_indices),
    )


# ------------------------------------------------------------------------------------------------ budgets & assembly
@dataclass(frozen=True)
class ContextBudgetConfig:
    """Budget thresholds for 4-Block App Builder / coding sessions.

    Defaults match 57.6K-74K shared Block-0 prefixes, 32K-64K normal active working sets,
    ~8% Block-2 working-state summary budget, and 150K-256K burst capacity.
    """
    max_context_tokens: int = 262_144          # 256K hard burst ceiling
    burst_threshold_tokens: int = 153_600      # 150K burst zone entry
    normal_working_set_tokens: int = 65_536    # 64K normal unique working set
    compact_trigger_tokens: int = 49_152       # 48K unique tokens triggers compaction
    summary_budget_ratio: float = 0.08         # ~8% budget for Block 2 summary
    summary_max_tokens: int | None = None
    reserve_output_tokens: int = 4_096
    keep_recent_turns: int = 4

    @property
    def effective_summary_max_tokens(self) -> int:
        if self.summary_max_tokens is not None:
            return max(64, self.summary_max_tokens)
        return max(256, int(self.compact_trigger_tokens * self.summary_budget_ratio))

    @property
    def effective_summary_max_chars(self) -> int:
        return self.effective_summary_max_tokens * 4


@dataclass(frozen=True)
class BlockTokenCounts:
    block0: int
    block1: int
    block2: int
    block3: int

    @property
    def unique(self) -> int:
        return self.block1 + self.block2 + self.block3

    @property
    def total(self) -> int:
        return self.block0 + self.unique


@dataclass(frozen=True)
class CompactionDecision:
    should_compact: bool
    in_burst_zone: bool
    exceeds_max_context: bool
    reason: str
    unique_tokens: int
    total_tokens: int
    compact_trigger_tokens: int
    max_context_tokens: int


@dataclass(frozen=True)
class PrefixBoundaries:
    """Exact message, char, and token boundaries for `--prompt-cache` checkpointing."""
    block0_message_end: int
    block1_message_end: int
    block2_message_end: int
    block0_char_end: int | None = None
    block1_char_end: int | None = None
    block2_char_end: int | None = None
    block0_token_end: int | None = None
    block1_token_end: int | None = None
    block2_token_end: int | None = None


@dataclass(frozen=True)
class AssembledContext:
    """Final ordered messages + canonical tools with exact prefix boundaries and budget stats."""
    messages: list[dict]
    tools: list[dict]
    block0_fingerprint: str
    block1_fingerprint: str
    block2_fingerprint: str
    boundaries: PrefixBoundaries
    token_counts: BlockTokenCounts
    compaction: CompactionDecision


@dataclass(frozen=True)
class CompactionResult:
    """Summary of an explicit compaction-boundary operation."""
    revision: int
    dropped_messages: int
    pruned_tool_outputs: int
    tokens_before: BlockTokenCounts
    tokens_after: BlockTokenCounts
    block0_fingerprint: str
    block1_fingerprint: str
    block2_fingerprint: str


def evaluate_compaction(counts: BlockTokenCounts, config: ContextBudgetConfig) -> CompactionDecision:
    """Check whether compaction is recommended while permitting bursts up to `max_context_tokens`."""
    usable_ceiling = max(1, config.max_context_tokens - config.reserve_output_tokens)
    exceeds_max = counts.total > config.max_context_tokens
    in_burst = counts.total >= config.burst_threshold_tokens and not exceeds_max
    if exceeds_max:
        should, reason = True, "max_context_exceeded"
    elif counts.total > usable_ceiling:
        should, reason = True, "output_headroom_low"
    elif counts.unique > config.compact_trigger_tokens:
        should, reason = True, "unique_tokens_exceeded"
    elif in_burst:
        should, reason = True, "burst_threshold_reached"
    else:
        should, reason = False, "ok"
    return CompactionDecision(
        should_compact=should,
        in_burst_zone=in_burst,
        exceeds_max_context=exceeds_max,
        reason=reason,
        unique_tokens=counts.unique,
        total_tokens=counts.total,
        compact_trigger_tokens=config.compact_trigger_tokens,
        max_context_tokens=config.max_context_tokens,
    )


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _template_ready_messages(messages: list[dict]) -> list[dict]:
    """Ensure tool-call arguments are parsed mappings before rendering through Jinja chat templates."""
    out: list[dict] = []
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            m = dict(msg)
            calls = []
            for call in msg["tool_calls"]:
                if isinstance(call, dict):
                    c = dict(call)
                    fn = c.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        c["function"] = dict(fn, arguments=_parse_call_args(fn["arguments"]))
                    elif isinstance(c.get("arguments"), str):
                        c["arguments"] = _parse_call_args(c["arguments"])
                    calls.append(c)
                else:
                    calls.append(call)
            m["tool_calls"] = calls
            out.append(m)
        else:
            out.append(msg)
    return out


def compute_prefix_boundaries(
    messages: list[dict],
    tools: list[dict] | None,
    block0_msg_end: int,
    block1_msg_end: int,
    block2_msg_end: int,
    *,
    template=None,
    tokenizer=None,
    template_kwargs: dict | None = None,
) -> PrefixBoundaries:
    """Compute exact Block-0/Block-1/Block-2 message, char, and token boundaries."""
    if template is None or not messages:
        return PrefixBoundaries(
            block0_message_end=block0_msg_end,
            block1_message_end=block1_msg_end,
            block2_message_end=block2_msg_end,
        )

    kw = dict(template_kwargs or {})
    render_msgs = _template_ready_messages(messages)
    full_prompt = template.render(render_msgs, tools=tools or None, add_generation_prompt=True, **kw)

    def char_boundary(msg_end: int) -> int | None:
        if msg_end == 0:
            if not tools:
                return 0
            probe = template.render(
                [{"role": "user", "content": _SENTINEL_USER_CONTENT}],
                tools=tools,
                add_generation_prompt=False,
                **kw,
            )
            marker = _SENTINEL_USER_CONTENT
            pos = probe.find(marker)
            if pos < 0:
                return None
            # Walk back to the start of the user turn header preceding the sentinel.
            im_start = probe.rfind("<|im_start|>user", 0, pos)
            prefix = probe[:im_start] if im_start >= 0 else probe[:pos]
            return len(prefix) if full_prompt.startswith(prefix) else None
        prefix = template.render(render_msgs[:msg_end], tools=tools or None, add_generation_prompt=False, **kw)
        return len(prefix) if full_prompt.startswith(prefix) else None

    c0 = char_boundary(block0_msg_end)
    c1 = char_boundary(block1_msg_end) if block1_msg_end != block0_msg_end else c0
    c2 = char_boundary(block2_msg_end) if block2_msg_end != block1_msg_end else c1

    t0 = t1 = t2 = None
    if tokenizer is not None:
        full_ids = tokenizer.encode(full_prompt, parse_special=True)

        def tok_boundary(char_end: int | None) -> int | None:
            if char_end is None:
                return None
            if char_end == 0:
                return 0
            p_ids = tokenizer.encode(full_prompt[:char_end], parse_special=True)
            return _common_prefix_len(full_ids, p_ids)

        t0 = tok_boundary(c0)
        t1 = tok_boundary(c1) if c1 != c0 else t0
        t2 = tok_boundary(c2) if c2 != c1 else t1

    return PrefixBoundaries(
        block0_message_end=block0_msg_end,
        block1_message_end=block1_msg_end,
        block2_message_end=block2_msg_end,
        block0_char_end=c0,
        block1_char_end=c1,
        block2_char_end=c2,
        block0_token_end=t0,
        block1_token_end=t1,
        block2_token_end=t2,
    )


def _split_recent_tail(messages: list[dict], keep_recent_turns: int) -> tuple[list[dict], list[dict]]:
    """Split `messages` into `(older, recent)` without ever orphaning `role == 'tool'` messages."""
    if not messages or keep_recent_turns <= 0:
        return list(messages), []

    # Group into atomic turn units:
    #   * an assistant message with tool_calls + its immediately following tool messages stay together
    #   * any standalone message is its own unit
    units: list[list[dict]] = []
    i = 0
    n = len(messages)
    while i < n:
        if messages[i].get("role") == "assistant" and messages[i].get("tool_calls"):
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                j += 1
            units.append(messages[i:j])
            i = j
        else:
            units.append([messages[i]])
            i += 1

    if len(units) <= keep_recent_turns:
        return [], [m for u in units for m in u]

    older_units = units[:-keep_recent_turns]
    recent_units = units[-keep_recent_turns:]
    # Ensure recent never begins with an orphaned tool result.
    while recent_units and recent_units[0][0].get("role") == "tool" and older_units:
        recent_units.insert(0, older_units.pop())
    return [m for u in older_units for m in u], [m for u in recent_units for m in u]


class ContextBlockManager:
    """Manages the 4-block immutable-prefix context lifecycle for a session.

    Key invariants:
      1. Block 0 (canonical tools + developer reference) is immutable after construction.
      2. Block 1 (project/repo anchor) is immutable after construction and strictly after Block 0.
      3. Block 2 (TaskSummaryBlock) renders byte-stably and is ONLY promoted from staged updates
         when `compact()` is explicitly called at a compaction boundary.
      4. Block 3 holds volatile active turns and can be pruned/compacted cleanly.
    """

    def __init__(
        self,
        block0: Block0Prefix,
        block1: Block1Anchor | None = None,
        summary: TaskSummaryBlock | None = None,
        config: ContextBudgetConfig | None = None,
        block2_role: str = "user",
    ):
        self.block0 = block0
        self.block1 = block1 if block1 is not None else Block1Anchor.build()
        self.config = config if config is not None else ContextBudgetConfig()
        self.block2_role = block2_role

        # Committed Block 2 snapshot: NEVER mutated between compactions!
        self._committed_summary: TaskSummaryBlock | None = summary.clone() if summary and not summary.is_empty() else None
        self._committed_summary_text: str = (
            self._committed_summary.render(max_chars=self.config.effective_summary_max_chars)
            if self._committed_summary is not None
            else ""
        )
        # Staging buffer for pending Block-2 updates (applied only on compact()).
        self._pending_summary: TaskSummaryBlock = (
            summary.clone() if summary is not None else TaskSummaryBlock()
        )
        self._tail_messages: list[dict] = []

    @property
    def committed_summary(self) -> TaskSummaryBlock | None:
        return self._committed_summary.clone() if self._committed_summary is not None else None

    @property
    def committed_summary_text(self) -> str:
        return self._committed_summary_text

    @property
    def pending_summary(self) -> TaskSummaryBlock:
        return self._pending_summary.clone()

    @property
    def tail_messages(self) -> list[dict]:
        return [copy.deepcopy(m) for m in self._tail_messages]

    def append_message(self, message: dict) -> None:
        """Append one volatile turn message to Block 3 without touching Blocks 0-2."""
        self._tail_messages.append(copy.deepcopy(message))

    def extend_messages(self, messages: list[dict]) -> None:
        """Append multiple volatile turn messages to Block 3 without touching Blocks 0-2."""
        self._tail_messages.extend(copy.deepcopy(m) for m in messages)

    def stage_summary_update(
        self,
        *,
        goal: str | None = None,
        acceptance_criteria: list[str] | None = None,
        open_errors: list[str] | None = None,
        next_step: str | None = None,
    ) -> None:
        """Stage Block-2 working-state changes for the next compaction boundary.

        Does NOT mutate the live committed Block 2 prefix until `compact()` is called.
        """
        if goal is not None:
            self._pending_summary.goal = goal
        if acceptance_criteria is not None:
            self._pending_summary.acceptance_criteria = list(acceptance_criteria)
        if open_errors is not None:
            self._pending_summary.open_errors = list(open_errors)
        if next_step is not None:
            self._pending_summary.next_step = next_step

    def stage_touched_file(
        self,
        path: str,
        *,
        symbols: tuple[str, ...] | list[str] = (),
        lines: str = "",
        note: str = "",
    ) -> None:
        """Stage a touched-file anchor for the next compaction boundary."""
        self._pending_summary.add_touched_file(path, symbols=symbols, lines=lines, note=note)

    def stage_ledger_entry(self, entry: ToolLedgerEntry) -> None:
        """Stage a tool-ledger entry for the next compaction boundary."""
        self._pending_summary.add_ledger_entry(entry)

    def stage_error(self, error: str) -> None:
        self._pending_summary.add_error(error)

    def resolve_staged_error(self, error_substring: str) -> None:
        self._pending_summary.resolve_error(error_substring)

    def _block2_messages(self) -> list[dict]:
        if not self._committed_summary_text:
            return []
        return [{"role": self.block2_role, "content": self._committed_summary_text}]

    def _count_blocks(self, block3_messages: list[dict], tokenizer=None) -> BlockTokenCounts:
        b0_msgs = self.block0.to_messages()
        b0_toks = estimate_text_tokens(self.block0.tools_json, tokenizer) + estimate_messages_tokens(b0_msgs, tokenizer)
        b1_toks = estimate_messages_tokens(self.block1.to_messages(), tokenizer)
        b2_toks = estimate_messages_tokens(self._block2_messages(), tokenizer)
        b3_toks = estimate_messages_tokens(block3_messages, tokenizer)
        return BlockTokenCounts(block0=b0_toks, block1=b1_toks, block2=b2_toks, block3=b3_toks)

    def check_compaction(self, extra_messages: list[dict] | None = None, *, tokenizer=None) -> CompactionDecision:
        """Evaluate whether current unique/total token counts cross compaction or burst thresholds."""
        tail = self._tail_messages + (list(extra_messages) if extra_messages else [])
        counts = self._count_blocks(tail, tokenizer=tokenizer)
        return evaluate_compaction(counts, self.config)

    def assemble(
        self,
        extra_messages: list[dict] | None = None,
        *,
        template=None,
        tokenizer=None,
        template_kwargs: dict | None = None,
    ) -> AssembledContext:
        """Assemble ordered `[Block 0, Block 1, Block 2, Block 3]` messages + canonical tools."""
        b0_msgs = self.block0.to_messages()
        b1_msgs = self.block1.to_messages()
        b2_msgs = self._block2_messages()
        b3_msgs = [copy.deepcopy(m) for m in self._tail_messages]
        if extra_messages:
            b3_msgs.extend(copy.deepcopy(m) for m in extra_messages)

        messages = b0_msgs + b1_msgs + b2_msgs + b3_msgs
        tools = self.block0.tools_list()

        b0_end = len(b0_msgs)
        b1_end = b0_end + len(b1_msgs)
        b2_end = b1_end + len(b2_msgs)

        boundaries = compute_prefix_boundaries(
            messages,
            tools,
            b0_end,
            b1_end,
            b2_end,
            template=template,
            tokenizer=tokenizer,
            template_kwargs=template_kwargs,
        )
        counts = self._count_blocks(b3_msgs, tokenizer=tokenizer)
        compaction = evaluate_compaction(counts, self.config)
        b1_combined_fp = sha256_text(f"{self.block0.fingerprint}\0{self.block1.fingerprint}")
        b2_fp = sha256_text(self._committed_summary_text) if self._committed_summary_text else ""

        return AssembledContext(
            messages=messages,
            tools=tools,
            block0_fingerprint=self.block0.fingerprint,
            block1_fingerprint=b1_combined_fp,
            block2_fingerprint=b2_fp,
            boundaries=boundaries,
            token_counts=counts,
            compaction=compaction,
        )

    def compact(
        self,
        *,
        keep_recent_turns: int | None = None,
        prune_stale: bool = True,
        ledger_extractor: Callable[[str, dict, Any], ToolLedgerEntry] | None = None,
        tokenizer=None,
    ) -> CompactionResult:
        """Execute an explicit compaction boundary.

        1. Distills tool calls from compacted-out Block-3 turns into Block 2's tool ledger.
        2. Promotes staged Block-2 updates into the committed snapshot (incrementing `revision`).
        3. Drops compacted-out Block-3 turns while keeping `keep_recent_turns` aligned on turn units.
        4. Optionally prunes superseded stale tool outputs in the remaining tail.
        5. Guarantees Block 0 and Block 1 remain byte-for-byte unchanged.
        """
        before = self._count_blocks(self._tail_messages, tokenizer=tokenizer)
        keep_n = self.config.keep_recent_turns if keep_recent_turns is None else max(0, keep_recent_turns)
        older, recent = _split_recent_tail(self._tail_messages, keep_n)

        if older:
            extractor = ledger_extractor
            if extractor is None:
                from serve.mcp_guard import extract_ledger_entry
                extractor = extract_ledger_entry
            for span in pair_tool_calls(older):
                entry = extractor(span.tool_name, span.arguments, older[span.tool_index].get("content"))
                self._pending_summary.add_ledger_entry(entry)

        pruned_count = 0
        if prune_stale and recent:
            pruned = prune_stale_tool_outputs(recent, keep_recent_turns=1)
            recent = pruned.messages
            pruned_count = pruned.pruned_count

        self._tail_messages = recent
        self._pending_summary.revision = (
            (self._committed_summary.revision if self._committed_summary is not None else 0) + 1
        )
        self._committed_summary = self._pending_summary.clone()
        self._committed_summary_text = self._committed_summary.render(
            max_chars=self.config.effective_summary_max_chars
        )

        after = self._count_blocks(self._tail_messages, tokenizer=tokenizer)
        b1_combined_fp = sha256_text(f"{self.block0.fingerprint}\0{self.block1.fingerprint}")
        b2_fp = sha256_text(self._committed_summary_text) if self._committed_summary_text else ""

        return CompactionResult(
            revision=self._committed_summary.revision,
            dropped_messages=len(older),
            pruned_tool_outputs=pruned_count,
            tokens_before=before,
            tokens_after=after,
            block0_fingerprint=self.block0.fingerprint,
            block1_fingerprint=b1_combined_fp,
            block2_fingerprint=b2_fp,
        )


def _join_nonempty(parts: list[str], sep: str) -> str:
    return sep.join(p for p in parts if p)


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out
