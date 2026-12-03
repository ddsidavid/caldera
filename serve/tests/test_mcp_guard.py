"""Tests for the opt-in MCP Guard reliability layer (`serve.mcp_guard`) and `--mcp-guard`."""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
from unittest import mock

import pytest

from serve.context_blocks import TaskSummaryBlock
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.mcp_guard import (
    INTERVENTION_OPEN,
    DuplicateCallTracker,
    MCPGuard,
    ToolCatalog,
    extract_ledger_entry,
    normalize_tool_result_content,
    normalize_tool_result_text,
    validate_tool_call,
)
from serve.service import Service
from serve.util.text import ByteTokenizer


ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
def _load_real_mcp_tools() -> list[dict]:
    core = [
        {
            "name": "workspace_list",
            "description": "List available workspace apps.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        },
        {
            "name": "workspace_describe",
            "description": "Describe workspace app schema, views, and roles.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]*$"},
                    "side": {"type": "string", "enum": ["staging", "live"]},
                },
                "required": ["slug"],
                "additionalProperties": False,
            },
        },
        {
            "name": "workspace_create",
            "description": "Create a new workspace app.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]*$"},
                    "title": {"type": "string"},
                },
                "required": ["slug", "title"],
                "additionalProperties": False,
            },
        },
        {
            "name": "workspace_read",
            "description": "Read rows from a named view.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string", "pattern": "^[a-z0-9][a-z0-9-]*$"},
                    "view": {"type": "string", "pattern": "^[a-z0-9_]+$"},
                    "asRole": {"type": "string"},
                    "params": {
                        "type": "object",
                        "additionalProperties": {"type": ["string", "number", "boolean", "null"]},
                    },
                },
                "required": ["slug", "view"],
                "additionalProperties": False,
            },
        },
        {
            "name": "workspace_query",
            "description": "Execute a structured read query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "definition": {"type": "object"},
                },
                "required": ["slug", "definition"],
                "additionalProperties": False,
            },
        },
        {
            "name": "workspace_docs_search",
            "description": "Search workspace platform documentation.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "mode": {"type": "string", "enum": ["howto", "reference", "all"]},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
        {
            "name": "workspace_build_status",
            "description": "Check latest build status for an app.",
            "inputSchema": {
                "type": "object",
                "properties": {"slug": {"type": "string"}},
                "required": ["slug"],
                "additionalProperties": False,
            },
        },
        {
            "name": "workspace_delete_apps",
            "description": "Soft-delete one or more apps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "slugs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "uniqueItems": True,
                    }
                },
                "required": ["slugs"],
                "additionalProperties": False,
            },
        },
    ]
    for i in range(len(core), 138):
        core.append({
            "name": f"workspace_tool_{i:03d}",
            "description": f"Synthetic catalog tool {i:03d} for deterministic prefix tests.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "required": ["id"],
                "additionalProperties": False,
            },
        })
    return core



# ------------------------------------------------------------------------------------------------ literal text normalization
def test_normalize_tool_result_text_unwraps_double_encoded_strings():
    source_code = '#!/usr/bin/env python3\ndef greet(name):\n    return f"Hello, {name}!"\n'
    double_encoded = json.dumps(source_code)
    assert "\\n" in double_encoded
    assert normalize_tool_result_text(double_encoded) == source_code

    html_preview = '<!doctype html>\n<html>\n  <body class="app"><h1>Readiness</h1></body>\n</html>'
    triple_encoded = json.dumps(json.dumps(html_preview))
    assert normalize_tool_result_text(triple_encoded) == html_preview

    # Already-literal text stays byte-for-byte unchanged
    assert normalize_tool_result_text(source_code) == source_code
    assert normalize_tool_result_text('plain text with "quoted" words') == 'plain text with "quoted" words'


def test_normalize_tool_result_text_preserves_valid_json_objects_and_arrays():
    obj = {"slug": "readiness", "tables": [{"name": "workers", "rows": 6}], "ok": True}
    raw_json = json.dumps(obj)
    assert normalize_tool_result_text(raw_json) == raw_json

    # Double-encoded JSON object unwraps once to clean single-encoded JSON object
    double_obj = json.dumps(raw_json)
    unwrapped = normalize_tool_result_text(double_obj)
    assert unwrapped == raw_json
    assert json.loads(unwrapped) == obj

    # JSON arrays and primitives preserved
    assert normalize_tool_result_text("[1, 2, 3]") == "[1, 2, 3]"
    assert normalize_tool_result_text("42") == "42"
    assert normalize_tool_result_text("true") == "true"
    assert normalize_tool_result_text(obj) == json.dumps(obj, ensure_ascii=False)
    assert normalize_tool_result_text(None) == ""

    # Multimodal content list normalizes text parts while leaving image parts intact
    parts = [
        {"type": "text", "text": json.dumps("line 1\nline 2")},
        {"type": "image", "source": "data:image/png;base64,AA=="},
    ]
    norm_parts, changed = normalize_tool_result_content(parts)
    assert changed is True
    assert norm_parts[0]["text"] == "line 1\nline 2"
    assert norm_parts[1] == parts[1]


# ------------------------------------------------------------------------------------------------ 127-repeat circuit breaker
def test_duplicate_call_tracker_intercepts_127_repeat_80_char_doc_read():
    tracker = DuplicateCallTracker(max_repeats=2)
    doc_chunk_80 = "# App Builder Surfaces\n\nThis guide covers named views, business roles, and code "
    assert len(doc_chunk_80) == 80
    args_a = {"uri": "appbuilder://docs/reference/surfaces-docs", "offset": 0, "limit": 80}
    args_b = {"limit": 80, "offset": 0, "uri": "appbuilder://docs/reference/surfaces-docs"}

    # Simulate Inkling's exact 127 consecutive identical 80-char doc reads
    triggered_calls = 0
    first_hash = None
    for i in range(1, 128):
        decision = tracker.record(
            "inkling-session-1",
            "resources/read",
            args_a if i % 2 else args_b,
            doc_chunk_80,
        )
        if first_hash is None:
            first_hash = decision.call_hash
        else:
            assert decision.call_hash == first_hash

        if i == 1:
            assert decision.triggered is False
            assert decision.intervention is None
            assert decision.repeat_count == 1
        else:
            triggered_calls += 1
            assert decision.triggered is True
            assert decision.repeat_count == i
            assert decision.intervention is not None
            payload = decision.intervention.to_dict()
            assert payload["kind"] == "duplicate_call_circuit_breaker"
            assert payload["tool_name"] == "resources/read"
            assert payload["repeat_count"] == i
            # Corrective guidance must mention offset/limit, Block-2 ledger, and advancing next step
            text = decision.intervention.to_text()
            assert INTERVENTION_OPEN in text
            assert "offset" in text and "limit" in text
            assert "Block-2" in text
            assert "next build" in text.lower() or "advance" in text.lower()

    assert triggered_calls == 126
    stats = tracker.stats()
    assert stats["calls_recorded"] == 127
    assert stats["duplicates_intercepted"] == 126

    # Advancing offset to read the next chunk must NOT trip the circuit breaker
    next_chunk = tracker.record(
        "inkling-session-1",
        "resources/read",
        {"uri": "appbuilder://docs/reference/surfaces-docs", "offset": 80, "limit": 1000},
        "home deployment pipelines...",
    )
    assert next_chunk.triggered is False
    assert next_chunk.repeat_count == 1


def test_duplicate_call_tracker_resets_when_result_changes():
    tracker = DuplicateCallTracker(max_repeats=2)
    args = {"slug": "readiness", "buildId": "bld_123456789012345678901234"}

    d1 = tracker.record("s1", "workspace_build_status", args, '{"status":"running","logs":["step 1"]}')
    assert not d1.triggered

    # Polling again while unchanged trips the circuit breaker
    d2 = tracker.record("s1", "workspace_build_status", args, '{"status":"running","logs":["step 1"]}')
    assert d2.triggered and d2.repeat_count == 2

    # Once build finishes and result changes, repeat counter resets cleanly!
    d3 = tracker.record("s1", "workspace_build_status", args, '{"status":"succeeded","previewVersion":2}')
    assert not d3.triggered and d3.repeat_count == 1


def test_duplicate_call_scan_messages_is_idempotent_and_prefix_stable():
    tracker = DuplicateCallTracker(max_repeats=2)
    chunk = "First 80 chars of the same 6,005-character document............................."
    base_history = [
        {"role": "user", "content": "Read the docs and build."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "resources/read", "arguments": '{"uri":"doc://x","offset":0,"limit":80}'}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": chunk},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c2", "type": "function", "function": {"name": "resources/read", "arguments": '{"uri":"doc://x","offset":0,"limit":80}'}}
        ]},
        {"role": "tool", "tool_call_id": "c2", "content": chunk},
    ]

    scan_turn2 = tracker.scan_messages(base_history, annotate=True)
    assert scan_turn2.triggered_count == 1
    assert INTERVENTION_OPEN not in scan_turn2.messages[2]["content"]
    assert INTERVENTION_OPEN in scan_turn2.messages[4]["content"]

    # Re-scanning already-annotated messages is idempotent (no double annotation)
    rescan = tracker.scan_messages(scan_turn2.messages, annotate=True)
    assert rescan.messages[4]["content"] == scan_turn2.messages[4]["content"]

    # Adding Turn 3 keeps Turn 2's message[4] byte-identical -> preserves KV prefix cache!
    turn3 = base_history + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c3", "type": "function", "function": {"name": "resources/read", "arguments": '{"uri":"doc://x","offset":0,"limit":80}'}}
        ]},
        {"role": "tool", "tool_call_id": "c3", "content": chunk},
    ]
    scan_turn3 = tracker.scan_messages(turn3, annotate=True)
    assert scan_turn3.triggered_count == 2
    assert scan_turn3.messages[:5] == scan_turn2.messages[:5]
    assert "repeat_count=3" in scan_turn3.messages[6]["content"]


# ------------------------------------------------------------------------------------------------ strict schema validation
def test_validate_tool_call_against_real_138_mcp_catalog():
    catalog = ToolCatalog(_load_real_mcp_tools())
    assert len(catalog) == 138

    # 1. Valid calls across key App Builder tools
    assert validate_tool_call("workspace_list", {}, catalog).valid
    assert validate_tool_call("workspace_describe", {"slug": "training-readiness", "side": "staging"}, catalog).valid
    assert validate_tool_call(
        "workspace_create",
        {"slug": "project-health", "title": "Project Health"},
        catalog,
    ).valid
    assert validate_tool_call(
        "workspace_read",
        {"slug": "project-health", "view": "worker_status", "params": {"asOf": "2027-02-02", "limit": 50, "active": True, "note": None}},
        catalog,
    ).valid
    assert validate_tool_call(
        "workspace_query",
        {"slug": "project-health", "definition": {"from": "workers", "select": ["worker_id", "full_name"]}},
        catalog,
    ).valid
    assert validate_tool_call(
        "workspace_docs_search",
        {"query": "named views role policy", "mode": "howto"},
        catalog,
    ).valid

    # 2. Unknown tool name (with close-match suggestion)
    unknown = validate_tool_call("workspace_describ", {"slug": "x"}, catalog)
    assert not unknown.valid
    assert unknown.errors[0].code == "unknown_tool"
    assert "workspace_describe" in unknown.errors[0].message

    # 3. Missing required property
    missing_req = validate_tool_call("workspace_create", {"slug": "project-health"}, catalog)
    assert not missing_req.valid
    assert any(e.code == "missing_required" and "title" in e.path for e in missing_req.errors)

    # 4. additionalProperties: false violation (e.g. putting `from` at top level of workspace_query)
    bad_extra = validate_tool_call(
        "workspace_query",
        {"slug": "project-health", "from": "workers", "definition": {"from": "workers", "select": ["id"]}},
        catalog,
    )
    assert not bad_extra.valid
    assert any(e.code == "additional_property" and "from" in e.path for e in bad_extra.errors)

    # 5. Enum violation
    bad_enum = validate_tool_call("workspace_describe", {"slug": "project-health", "side": "production"}, catalog)
    assert not bad_enum.valid
    assert any(e.code == "enum_mismatch" and "side" in e.path for e in bad_enum.errors)

    # 6. Pattern violation on slug / view
    bad_pat = validate_tool_call("workspace_create", {"slug": "INVALID SLUG!", "title": "Ok"}, catalog)
    assert not bad_pat.valid
    assert any(e.code == "pattern_mismatch" and "slug" in e.path for e in bad_pat.errors)

    # 7. Type mismatch including bool-vs-int strictness & nested additionalProperties subschema
    bad_type = validate_tool_call(
        "workspace_read",
        {"slug": "project-health", "view": "worker_status", "params": {"bad": {"nested": 1}}},
        catalog,
    )
    assert not bad_type.valid
    assert any(e.code == "type_mismatch" and "params.bad" in e.path for e in bad_type.errors)

    # 8. Array minItems and uniqueItems constraints
    empty_slugs = validate_tool_call("workspace_delete_apps", {"slugs": []}, catalog)
    assert not empty_slugs.valid
    assert any(e.code == "min_items" for e in empty_slugs.errors)

    dup_slugs = validate_tool_call("workspace_delete_apps", {"slugs": ["app-a", "app-a"]}, catalog)
    assert not dup_slugs.valid
    assert any(e.code == "unique_items" for e in dup_slugs.errors)

    # 9. Invalid JSON string arguments
    bad_json = validate_tool_call("workspace_describe", "{slug: broken}", catalog)
    assert not bad_json.valid
    assert bad_json.errors[0].code == "invalid_json"

    # 10. Strict bool vs integer check
    int_catalog = ToolCatalog([{
        "name": "page_read",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100}},
            "required": ["limit"],
            "additionalProperties": False,
        },
    }])
    assert validate_tool_call("page_read", {"limit": 50}, int_catalog).valid
    bool_for_int = validate_tool_call("page_read", {"limit": True}, int_catalog)
    assert not bool_for_int.valid
    assert bool_for_int.errors[0].code == "type_mismatch"


# ------------------------------------------------------------------------------------------------ ledger extraction
def test_extract_ledger_entry_distills_all_five_app_builder_tools():
    # 1. workspace_describe
    describe_resp = {
        "slug": "training-readiness",
        "side": "staging",
        "title": "Training Readiness",
        "previewVersion": 3,
        "liveVersion": 1,
        "tables": [
            {"name": "workers", "columns": ["id", "name", "role", "site"]},
            {"name": "events", "columns": ["id", "worker_id", "kind", "effective_date", "expires_at"]},
        ],
        "views": [{"name": "readiness_board"}, {"name": "audit_events"}],
        "roles": [{"id": "training_ops"}, {"id": "supervisor"}],
    }
    e1 = extract_ledger_entry("workspace_describe", {"slug": "training-readiness"}, json.dumps(describe_resp))
    assert e1.status == "ok"
    assert 1 <= len(e1.outcome.splitlines()) <= 3
    assert "training-readiness" in e1.outcome
    assert "workers(4 cols)" in e1.outcome
    assert "readiness_board" in e1.outcome

    # 2. workspace_read
    read_resp = {
        "view": "readiness_board",
        "rows": [{"worker_id": f"w{i}", "name": f"Worker {i}", "eligible": i % 2 == 0} for i in range(45)],
        "truncated": False,
    }
    e2 = extract_ledger_entry("workspace_read", {"slug": "training-readiness", "view": "readiness_board", "asRole": "supervisor"}, read_resp)
    assert e2.status == "ok"
    assert 1 <= len(e2.outcome.splitlines()) <= 3
    assert "rows=45" in e2.outcome
    assert "asRole=supervisor" in e2.outcome
    assert "worker_id" in e2.outcome

    # 3. workspace_query
    query_resp = {"rows": [{"total_earned": 1200, "job_count": 2}]}
    e3 = extract_ledger_entry(
        "workspace_query",
        {"slug": "field-tracker", "definition": {"from": "earned_ledger", "select": ["total_earned"]}},
        json.dumps(query_resp),
    )
    assert e3.status == "ok"
    assert 1 <= len(e3.outcome.splitlines()) <= 3
    assert "from=earned_ledger" in e3.outcome
    assert "1200" in e3.outcome

    # 4. workspace_docs_search synthetic fixture
    real_search_data = {
        "query": "named views role policy",
        "result": json.dumps({
            "results": [
                {"uri": "appbuilder://docs/views", "title": "Named Views"},
                {"uri": "appbuilder://docs/roles", "title": "Role Policies"},
                {"uri": "appbuilder://docs/queries", "title": "Structured Queries"},
                {"uri": "appbuilder://docs/forms", "title": "Forms Builder"},
                {"uri": "appbuilder://docs/migrations", "title": "Schema Migrations"},
            ]
        }),
    }
    e4 = extract_ledger_entry("workspace_docs_search", {"query": real_search_data["query"], "mode": "howto"}, real_search_data["result"])
    assert e4.status == "ok"
    assert 1 <= len(e4.outcome.splitlines()) <= 3
    assert "hits=5" in e4.outcome
    assert "appbuilder://docs/" in e4.outcome

    # 5. workspace_build_status with 200 log lines distilled to <= 3 lines
    build_resp = {
        "buildId": "bld_0123456789abcdef01234567",
        "status": "failed",
        "commit": "a1b2c3d4e5f67890",
        "stack": "node",
        "durationMs": 4210,
        "reason": "SyntaxError in app.js:42",
        "logs": [f"log line {i}" for i in range(198)] + ["Compiling bundle...", "Error: Unexpected token '}' at app.js:42"],
    }
    e5 = extract_ledger_entry("workspace_build_status", {"slug": "training-readiness"}, json.dumps(build_resp))
    assert e5.status == "ok"
    assert 1 <= len(e5.outcome.splitlines()) <= 3
    assert "failed" in e5.outcome
    assert "SyntaxError in app.js:42" in e5.outcome
    assert "Unexpected token" in e5.outcome

    # Plugs straight into TaskSummaryBlock and deduplicates repeat entries
    summary = TaskSummaryBlock(goal="Ship app")
    summary.add_ledger_entry(e1)
    summary.add_ledger_entry(e1)
    summary.add_ledger_entry(e4)
    rendered = summary.render()
    assert "[ok x2] workspace_describe" in rendered
    assert "workspace_docs_search" in rendered


# ------------------------------------------------------------------------------------------------ opt-in HTTP integration
def test_mcp_guard_http_opt_in_openai_and_anthropic():
    double_encoded_code = json.dumps('def app():\n    return "ready"\n')
    chunk_80 = "A" * 80

    # --- 1. Stock default OFF: untouched transport, no intervention, no mcp_guard key on /v1/status
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CALDERA_MCP_GUARD", None)
        os.environ.pop("CALDERA_CANONICAL_TOOLS", None)

        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok", max_context=16384)
        svc = Service(engine, tok, TEMPLATE)
        httpd = serve(svc, port=0)
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        try:
            req = {
                "model": svc.model,
                "max_tokens": 16,
                "reasoning_effort": "none",
                "messages": [
                    {"role": "user", "content": "read"},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "content": double_encoded_code},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                    ]},
                    {"role": "tool", "tool_call_id": "c2", "content": double_encoded_code},
                ],
            }
            conn.request("POST", "/v1/chat/completions", json.dumps(req), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 200, resp.read()
            resp.read()
            stock_prompt = tok.decode(engine.last_prompt)
            assert double_encoded_code in stock_prompt
            assert INTERVENTION_OPEN not in stock_prompt

            conn.request("GET", "/v1/status")
            resp = conn.getresponse()
            status = json.loads(resp.read())
            assert "mcp_guard" not in status
        finally:
            conn.close()
            httpd.shutdown()
            httpd.server_close()

    # --- 2. Opt-in ON via svc.mcp_guard_enabled = True (OpenAI + Anthropic paths)
    tok = ByteTokenizer()
    engine = MockEngine(tok, "ok", max_context=16384)
    svc = Service(engine, tok, TEMPLATE)
    svc.mcp_guard_enabled = True
    httpd = serve(svc, port=0)
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
    try:
        # OpenAI Chat Completions path
        oa_req = {
            "model": svc.model,
            "max_tokens": 16,
            "reasoning_effort": "none",
            "messages": [
                {"role": "user", "content": "read"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": double_encoded_code},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}
                ]},
                {"role": "tool", "tool_call_id": "c2", "content": double_encoded_code},
            ],
        }
        conn.request("POST", "/v1/chat/completions", json.dumps(oa_req), {
            "Content-Type": "application/json",
            "x-session-id": "sess-oa",
        })
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 200, body
        oa_prompt = tok.decode(engine.last_prompt)
        assert 'def app():\n    return "ready"\n' in oa_prompt
        assert double_encoded_code not in oa_prompt
        assert INTERVENTION_OPEN in oa_prompt

        # Anthropic Messages path
        an_req = {
            "model": svc.model,
            "max_tokens": 16,
            "thinking": {"type": "disabled"},
            "messages": [
                {"role": "user", "content": "read docs"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_1", "name": "resources/read", "input": {"uri": "doc://1", "offset": 0, "limit": 80}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": json.dumps(chunk_80)}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "tu_2", "name": "resources/read", "input": {"uri": "doc://1", "offset": 0, "limit": 80}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_2", "content": json.dumps(chunk_80)}
                ]},
            ],
        }
        conn.request("POST", "/v1/messages", json.dumps(an_req), {
            "Content-Type": "application/json",
            "x-session-id": "sess-an",
        })
        resp = conn.getresponse()
        body = resp.read()
        assert resp.status == 200, body
        an_prompt = tok.decode(engine.last_prompt)
        assert chunk_80 in an_prompt
        assert json.dumps(chunk_80) not in an_prompt
        assert INTERVENTION_OPEN in an_prompt
        assert "offset" in an_prompt and "limit" in an_prompt

        # Verify compact stats exposed on /v1/status
        conn.request("GET", "/v1/status")
        resp = conn.getresponse()
        status = json.loads(resp.read())
        assert resp.status == 200
        gstats = status["mcp_guard"]
        assert gstats["enabled"] is True
        assert gstats["requests_processed"] == 2
        assert gstats["results_normalized"] == 4
        assert gstats["duplicates_intercepted"] == 2
        assert gstats["tracker"]["active_sessions"] == 2
    finally:
        conn.close()
        httpd.shutdown()
        httpd.server_close()
