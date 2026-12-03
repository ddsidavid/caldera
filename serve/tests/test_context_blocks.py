"""Tests for 4-Block Immutable-Prefix Context Manager (`serve.context_blocks`) and `--canonical-tools`."""
from __future__ import annotations

import copy
import http.client
import json
import os
import random
from pathlib import Path
from unittest import mock

import pytest

from serve import frontend
from serve.config import build_parser, model_settings, parse_settings
from serve.context_blocks import (
    Block0Prefix,
    Block1Anchor,
    BlockTokenCounts,
    ContextBlockManager,
    ContextBudgetConfig,
    TaskSummaryBlock,
    ToolLedgerEntry,
    TouchedFile,
    canonicalize_schema,
    canonicalize_tools,
    evaluate_compaction,
    normalize_mcp_tool,
    prune_stale_tool_outputs,
)
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages
from serve.handler import serve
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
            "description": f"Synthetic catalog tool {i:03d} for deterministic 138-tool prefix canonicalization tests. " + ("Supports filtering, pagination, schema validation, and audit logging. " * 22),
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



def _shuffle_dict_keys(obj, rng: random.Random):
    """Recursively copy `obj` with every dict's keys inserted in random order (preserving list order)."""
    if isinstance(obj, dict):
        keys = list(obj.keys())
        rng.shuffle(keys)
        return {k: _shuffle_dict_keys(obj[k], rng) for k in keys}
    if isinstance(obj, list):
        return [_shuffle_dict_keys(x, rng) for x in obj]
    return obj


# ------------------------------------------------------------------------------------------------ Block 0 canonicalization
def test_canonicalize_real_138_tools_shuffled_order_and_keys():
    real_tools = _load_real_mcp_tools()
    baseline = canonicalize_tools(real_tools)
    assert len(baseline.tools) == 138
    assert len(baseline.fingerprint) == 64
    names = [t["name"] for t in baseline.tools]
    assert names == sorted(names)

    # Confirm original input was not mutated
    assert [t["name"] for t in real_tools] != names

    # Shuffling both tool list order AND nested schema dict keys must produce identical bytes & SHA-256
    for seed in (1, 17, 42, 99):
        rng = random.Random(seed)
        permuted = [_shuffle_dict_keys(t, rng) for t in real_tools]
        rng.shuffle(permuted)
        got = canonicalize_tools(permuted)
        assert got.fingerprint == baseline.fingerprint
        assert got.canonical_json == baseline.canonical_json
        assert [t["name"] for t in got.tools] == names

    # Verify list semantics (e.g. enum / oneOf order) were NOT altered
    describe = next(t for t in baseline.tools if t["name"] == "workspace_describe")
    assert describe["inputSchema"]["properties"]["side"]["enum"] == ["staging", "live"]


def test_canonical_138_tools_render_byte_identical_prompt():
    real_tools = _load_real_mcp_tools()
    openai_a = [normalize_mcp_tool(t, style="openai") for t in real_tools]
    rng = random.Random(123)
    openai_b = [_shuffle_dict_keys(t, rng) for t in openai_a]
    rng.shuffle(openai_b)

    req_a = {
        "messages": [{"role": "system", "content": "Build clean apps."}, {"role": "user", "content": "Start."}],
        "tools": openai_a,
    }
    req_b = {
        "messages": [{"role": "system", "content": "Build clean apps."}, {"role": "user", "content": "Start."}],
        "tools": openai_b,
    }
    msgs_a, tools_a, kw_a = openai_to_messages(req_a, canonical_tools=True)
    msgs_b, tools_b, kw_b = openai_to_messages(req_b, canonical_tools=True)
    prompt_a = TEMPLATE.render(msgs_a, tools=tools_a, **kw_a)
    prompt_b = TEMPLATE.render(msgs_b, tools=tools_b, **kw_b)
    assert prompt_a == prompt_b
    assert len(prompt_a) > 200_000  # realistic compact 138-tool MCP Block-0 prefix (~206 KB rendered)

    # Anthropic shape with shuffled order & keys must also produce identical canonical tools
    anth_a = [normalize_mcp_tool(t, style="anthropic") for t in real_tools]
    anth_b = [_shuffle_dict_keys(t, rng) for t in anth_a]
    rng.shuffle(anth_b)
    _, atools_a, _ = anthropic_to_messages({"messages": [{"role": "user", "content": "hi"}], "tools": anth_a}, canonical_tools=True)
    _, atools_b, _ = anthropic_to_messages({"messages": [{"role": "user", "content": "hi"}], "tools": anth_b}, canonical_tools=True)
    assert canonicalize_tools(atools_a).fingerprint == canonicalize_tools(atools_b).fingerprint
    assert canonicalize_tools(atools_a).fingerprint == canonicalize_tools(tools_a).fingerprint


# ------------------------------------------------------------------------------------------------ 4-Block assembly & boundaries
def test_four_block_assembly_and_exact_prefix_boundaries():
    real_tools = [normalize_mcp_tool(t, style="template") for t in _load_real_mcp_tools()[:12]]
    block0 = Block0Prefix.build(
        real_tools,
        system_instructions="You are an App Builder agent.",
        developer_reference="Always verify views and policies before preview.",
    )
    anchor_a = Block1Anchor.build(
        project_id="training-readiness",
        schema_summary="tables: workers(id, name), events(id, worker_id, status)",
        repo_layout="index.html, app.js, styles.css",
    )
    anchor_b = Block1Anchor.build(
        project_id="dispatch-board",
        schema_summary="tables: slots(id, crew_id), assignments(id, slot_id)",
        repo_layout="index.html, board.js",
    )
    summary_a = TaskSummaryBlock(
        goal="Build training readiness dashboard",
        acceptance_criteria=["Show 6 workers on Feb 2", "Role-scoped reads"],
        touched_files=[TouchedFile("app.js", symbols=("renderBoard",), lines="L1-L80")],
        next_step="Define readiness named view",
        revision=1,
    )

    tok = ByteTokenizer()
    mgr_a = ContextBlockManager(block0, anchor_a, summary=summary_a)
    mgr_a.append_message({"role": "user", "content": "Create the worker_status view."})
    ctx_a = mgr_a.assemble(template=TEMPLATE, tokenizer=tok, template_kwargs={"enable_thinking": False})

    mgr_b = ContextBlockManager(block0, anchor_b)
    mgr_b.append_message({"role": "user", "content": "Inspect dispatch slots."})
    ctx_b = mgr_b.assemble(template=TEMPLATE, tokenizer=tok, template_kwargs={"enable_thinking": False})

    # Ordering: Block 0 -> Block 1 -> Block 2 -> Block 3
    assert ctx_a.boundaries.block0_message_end == 1
    assert ctx_a.boundaries.block1_message_end == 2
    assert ctx_a.boundaries.block2_message_end == 3
    assert len(ctx_a.messages) == 4
    assert ctx_a.messages[0]["role"] == "system"
    assert "[BLOCK 1: PROJECT ANCHOR]" in ctx_a.messages[1]["content"]
    assert "[BLOCK 2: WORKING-STATE SUMMARY rev=1]" in ctx_a.messages[2]["content"]
    assert ctx_a.messages[3]["content"] == "Create the worker_status view."

    # Exact char and token prefix match across two different projects sharing Block 0!
    assert ctx_a.block0_fingerprint == ctx_b.block0_fingerprint
    assert ctx_a.block1_fingerprint != ctx_b.block1_fingerprint
    assert ctx_a.boundaries.block0_char_end == ctx_b.boundaries.block0_char_end
    assert ctx_a.boundaries.block0_token_end == ctx_b.boundaries.block0_token_end
    assert ctx_a.boundaries.block0_char_end is not None and ctx_a.boundaries.block0_char_end > 0
    assert ctx_a.boundaries.block1_char_end > ctx_a.boundaries.block0_char_end
    assert ctx_a.boundaries.block2_char_end > ctx_a.boundaries.block1_char_end

    prompt_a = TEMPLATE.render(ctx_a.messages, tools=ctx_a.tools, enable_thinking=False)
    prompt_b = TEMPLATE.render(ctx_b.messages, tools=ctx_b.tools, enable_thinking=False)
    c0 = ctx_a.boundaries.block0_char_end
    assert prompt_a[:c0] == prompt_b[:c0]
    ids_a = tok.encode(prompt_a, parse_special=True)
    ids_b = tok.encode(prompt_b, parse_special=True)
    t0 = ctx_a.boundaries.block0_token_end
    assert ids_a[:t0] == ids_b[:t0]

    # Tools-only Block 0 (no system instructions) also computes exact Block-0 boundary
    tools_only_b0 = Block0Prefix.build(real_tools)
    mgr_tools_only = ContextBlockManager(tools_only_b0, anchor_a)
    mgr_tools_only.append_message({"role": "user", "content": "Hello"})
    ctx_to = mgr_tools_only.assemble(template=TEMPLATE, tokenizer=tok, template_kwargs={"enable_thinking": False})
    assert ctx_to.boundaries.block0_message_end == 0
    assert ctx_to.boundaries.block1_message_end == 1
    assert ctx_to.boundaries.block0_char_end is not None and ctx_to.boundaries.block0_char_end > 0
    assert ctx_to.boundaries.block1_char_end > ctx_to.boundaries.block0_char_end


# ------------------------------------------------------------------------------------------------ Block 2 stability & compaction
def test_block2_is_byte_stable_and_only_mutated_at_compaction_boundaries():
    tools = [normalize_mcp_tool(t, style="template") for t in _load_real_mcp_tools()[:6]]
    block0 = Block0Prefix.build(tools, system_instructions="System.")
    block1 = Block1Anchor.build(project_id="field-tracker", schema_summary="tables: jobs, photos")
    initial_summary = TaskSummaryBlock(
        goal="Track field capture to earned dollars",
        acceptance_criteria=["PM sees corrected total $1,200"],
        touched_files=[
            TouchedFile("server.py", symbols=("do_POST", "do_GET"), lines="L10-L120"),
            TouchedFile("app.js", symbols=("refreshSummary",), lines="L1-L40"),
        ],
        next_step="Add foreman completion endpoint",
    )

    # Byte-stability regardless of touched_files insertion order
    reordered = TaskSummaryBlock(
        goal="Track field capture to earned dollars",
        acceptance_criteria=["PM sees corrected total $1,200"],
        touched_files=[
            TouchedFile("app.js", symbols=("refreshSummary",), lines="L1-L40"),
            TouchedFile("server.py", symbols=("do_GET", "do_POST"), lines="L10-L120"),
        ],
        next_step="Add foreman completion endpoint",
    )
    assert initial_summary.render() == reordered.render()
    assert TaskSummaryBlock.from_dict(initial_summary.to_dict()).render() == initial_summary.render()

    tok = ByteTokenizer()
    mgr = ContextBlockManager(block0, block1, summary=initial_summary)
    ctx1 = mgr.assemble(template=TEMPLATE, tokenizer=tok, template_kwargs={"enable_thinking": False})

    # Staging updates and adding turns MUST NOT mutate Block 2 until compact()!
    mgr.stage_summary_update(next_step="Run verification suite")
    mgr.stage_touched_file("routes.json", lines="L1-L20", note="manifest")
    mgr.stage_error("409 conflict missing audit row")
    mgr.append_message({"role": "user", "content": "Inspect staging schema"})
    mgr.append_message({
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "workspace_describe", "arguments": {"slug": "field-tracker"}}}],
    })
    mgr.append_message({
        "role": "tool",
        "tool_call_id": "c1",
        "content": json.dumps({"slug": "field-tracker", "tables": [{"name": "jobs", "columns": ["id", "amount"]}], "previewVersion": 1}),
    })
    mgr.append_message({"role": "user", "content": "Now update views."})

    ctx2 = mgr.assemble(template=TEMPLATE, tokenizer=tok, template_kwargs={"enable_thinking": False})
    assert ctx2.block0_fingerprint == ctx1.block0_fingerprint
    assert ctx2.block1_fingerprint == ctx1.block1_fingerprint
    assert ctx2.block2_fingerprint == ctx1.block2_fingerprint
    assert mgr.committed_summary_text == ctx1.messages[2]["content"]
    assert "routes.json" not in ctx2.messages[2]["content"]

    # Prompt prefix through Block 2 stays 100% byte-identical between compactions!
    p1 = TEMPLATE.render(ctx1.messages, tools=ctx1.tools, enable_thinking=False)
    p2 = TEMPLATE.render(ctx2.messages, tools=ctx2.tools, enable_thinking=False)
    assert p1[: ctx1.boundaries.block2_char_end] == p2[: ctx2.boundaries.block2_char_end]

    # Boundary calculation also gracefully handles OpenAI JSON-string tool_call arguments
    ctx_str_args = mgr.assemble(
        extra_messages=[
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c9", "type": "function", "function": {"name": "workspace_list", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c9", "content": "[]"},
        ],
        template=TEMPLATE,
        tokenizer=tok,
        template_kwargs={"enable_thinking": False},
    )
    assert ctx_str_args.boundaries.block2_char_end == ctx1.boundaries.block2_char_end

    # Now trigger an explicit compaction boundary
    res = mgr.compact(keep_recent_turns=1, tokenizer=tok)
    assert res.revision == 1
    assert res.dropped_messages == 3
    assert res.block0_fingerprint == ctx1.block0_fingerprint
    assert res.block1_fingerprint == ctx1.block1_fingerprint
    assert res.block2_fingerprint != ctx1.block2_fingerprint

    ctx3 = mgr.assemble(template=TEMPLATE, tokenizer=tok, template_kwargs={"enable_thinking": False})
    b2_text = ctx3.messages[2]["content"]
    assert "rev=1" in b2_text
    assert "routes.json" in b2_text
    assert "workspace_describe" in b2_text
    assert "409 conflict missing audit row" in b2_text
    assert "Run verification suite" in b2_text
    # Remaining Block 3 starts cleanly with the kept user turn (no orphaned tool messages)
    assert len(ctx3.messages) == 4
    assert ctx3.messages[3] == {"role": "user", "content": "Now update views."}

    # Block 0 + Block 1 prefix STILL byte-identical across compaction!
    p3 = TEMPLATE.render(ctx3.messages, tools=ctx3.tools, enable_thinking=False)
    assert p1[: ctx1.boundaries.block1_char_end] == p3[: ctx3.boundaries.block1_char_end]


def test_block2_summary_respects_budget_cap():
    summary = TaskSummaryBlock(
        goal="Build full custom dashboard",
        open_errors=["missing route manifest"],
        next_step="Write manifest.json",
    )
    for i in range(40):
        summary.add_ledger_entry(
            ToolLedgerEntry(
                tool_name="workspace_read",
                args_digest=f"digest_{i:04d}",
                args_summary=f"view='view_{i}'",
                outcome=f"view=view_{i} rows={i * 10} columns: id, name, status, updated_at, extra_payload_{i}",
            )
        )
    full = summary.render()
    capped = summary.render(max_chars=900)
    assert len(full) > 900
    assert len(capped) <= 900
    assert "Build full custom dashboard" in capped
    assert "missing route manifest" in capped
    assert "Write manifest.json" in capped
    assert "earlier ledger entries compacted" in capped


# ------------------------------------------------------------------------------------------------ Block 3 stale pruning
def test_prune_stale_workspace_describe_and_duplicate_file_reads():
    big_describe_v1 = json.dumps({
        "slug": "readiness",
        "side": "staging",
        "previewVersion": 1,
        "tables": [{"name": f"t_{i}", "columns": ["id", "val", "ts"]} for i in range(25)],
    })
    big_describe_v2 = json.dumps({
        "slug": "readiness",
        "side": "staging",
        "previewVersion": 2,
        "tables": [{"name": f"t_{i}", "columns": ["id", "val", "ts"]} for i in range(26)],
    })
    live_describe = json.dumps({
        "slug": "readiness",
        "side": "live",
        "liveVersion": 1,
        "tables": [{"name": "t_0", "columns": ["id"]}],
    })
    big_file = "\n".join(f"line {i}: def helper_{i}(): return {i}" for i in range(60))
    slice_2 = "\n".join(f"line {i}: def other_{i}(): return {i}" for i in range(60, 120))

    messages = [
        {"role": "user", "content": "Inspect app and files"},
        # Turn 1: staging describe + live describe + read_file slice 1
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "workspace_describe", "arguments": '{"slug":"readiness"}'}},
                {"id": "c2", "type": "function", "function": {"name": "workspace_describe", "arguments": '{"slug":"readiness","side":"live"}'}},
                {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.py","start_line":1,"end_line":60}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": big_describe_v1},
        {"role": "tool", "tool_call_id": "c2", "content": live_describe},
        {"role": "tool", "tool_call_id": "c3", "content": big_file},
        # Turn 2: read_file slice 2 (different range -> must NOT supersede slice 1!)
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.py","start_line":61,"end_line":120}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c4", "content": slice_2},
        # Turn 3: newer staging describe + duplicate read_file slice 1
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c5", "type": "function", "function": {"name": "workspace_describe", "arguments": '{"slug":"readiness","side":"staging"}'}},
                {"id": "c6", "type": "function", "function": {"name": "read_file", "arguments": '{"end_line":60,"path":"app.py","start_line":1}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c5", "content": big_describe_v2},
        {"role": "tool", "tool_call_id": "c6", "content": big_file},
    ]
    before = copy.deepcopy(messages)
    pruned = prune_stale_tool_outputs(messages, keep_recent_turns=1)

    # Input untouched
    assert messages == before
    # Message count preserved (no broken assistant/tool pairing)
    assert len(pruned.messages) == len(messages)
    assert pruned.pruned_count == 2
    assert set(pruned.pruned_indices) == {2, 4}
    assert pruned.chars_saved > 2000
    assert "[pruned superseded output: workspace_describe" in pruned.messages[2]["content"]
    assert pruned.messages[3]["content"] == live_describe  # live side NOT pruned
    assert "[pruned superseded output: read_file" in pruned.messages[4]["content"]
    assert pruned.messages[6]["content"] == slice_2  # distinct line range NOT pruned
    assert pruned.messages[8]["content"] == big_describe_v2  # latest describe kept
    assert pruned.messages[9]["content"] == big_file  # latest read kept


# ------------------------------------------------------------------------------------------------ compaction thresholds
def test_compaction_thresholds_and_256k_burst_capacity():
    cfg = ContextBudgetConfig()  # 48K compact trigger, 150K burst, 256K max
    assert cfg.max_context_tokens == 262_144
    assert cfg.effective_summary_max_tokens == int(cfg.compact_trigger_tokens * 0.08)

    # Normal working set: 68K Block-0 + 36K unique = 104K total -> OK
    ok = evaluate_compaction(BlockTokenCounts(block0=68_000, block1=4_000, block2=2_000, block3=30_000), cfg)
    assert not ok.should_compact
    assert not ok.in_burst_zone
    assert not ok.exceeds_max_context
    assert ok.reason == "ok"

    # Unique tokens exceed compact_trigger_tokens (55K > 49,152) -> compact recommended, not in burst
    trig = evaluate_compaction(BlockTokenCounts(block0=68_000, block1=4_000, block2=3_000, block3=48_000), cfg)
    assert trig.should_compact
    assert not trig.in_burst_zone
    assert not trig.exceeds_max_context
    assert trig.reason == "unique_tokens_exceeded"

    # 180K total burst (68K Block-0 + 112K unique) -> allowed within 256K ceiling, flagged in_burst_zone
    burst = evaluate_compaction(BlockTokenCounts(block0=68_000, block1=4_000, block2=3_500, block3=104_500), cfg)
    assert burst.should_compact
    assert burst.in_burst_zone
    assert not burst.exceeds_max_context

    # Exceeding 256K -> exceeds_max_context
    over = evaluate_compaction(BlockTokenCounts(block0=74_000, block1=6_000, block2=4_000, block3=185_000), cfg)
    assert over.should_compact
    assert over.exceeds_max_context
    assert over.reason == "max_context_exceeded"


# ------------------------------------------------------------------------------------------------ CLI / env / HTTP opt-in
def test_canonical_tools_config_and_http_opt_in():
    ap = build_parser()
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CALDERA_CANONICAL_TOOLS", None)
        os.environ.pop("CALDERA_MCP_GUARD", None)
        args_default = parse_settings(ap, ["--mock-engine"])[0]
        assert args_default.canonical_tools is False
        assert args_default.mcp_guard is False

        args_cli = parse_settings(ap, ["--mock-engine", "--canonical-tools", "--mcp-guard"])[0]
        assert args_cli.canonical_tools is True
        assert args_cli.mcp_guard is True

    with mock.patch.dict(os.environ, {"CALDERA_CANONICAL_TOOLS": "1", "CALDERA_MCP_GUARD": "1"}):
        args_env = parse_settings(ap, ["--mock-engine"])[0]
        assert args_env.canonical_tools is True
        assert args_env.mcp_guard is True

    # Verify stock default preserves first-sight tool order (no regression)
    frontend._TOOL_ORDERS.clear()
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("CALDERA_CANONICAL_TOOLS", None)
        tools_in = [
            {"type": "function", "function": {"name": "zebra", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "alpha", "parameters": {"type": "object", "properties": {}}}},
        ]
        _, stock_tools, _ = openai_to_messages({"messages": [{"role": "user", "content": "hi"}], "tools": tools_in})
        assert [t["name"] for t in stock_tools] == ["zebra", "alpha"]

    # End-to-end HTTP test with canonical_tools enabled on Service
    real_tools = [normalize_mcp_tool(t, style="openai") for t in _load_real_mcp_tools()[:15]]
    rng = random.Random(55)
    shuffled_tools = [_shuffle_dict_keys(t, rng) for t in real_tools]
    rng.shuffle(shuffled_tools)

    tok = ByteTokenizer()
    engine = MockEngine(tok, "ok", max_context=65536)
    svc = Service(engine, tok, TEMPLATE)
    svc.canonical_tools = True
    httpd = serve(svc, port=0)
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
    try:
        prompts = []
        for tlist in (real_tools, shuffled_tools):
            body = json.dumps({
                "model": svc.model,
                "messages": [{"role": "user", "content": "go"}],
                "tools": tlist,
                "max_tokens": 16,
                "reasoning_effort": "none",
            })
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == 200, raw
            prompts.append(tok.decode(engine.last_prompt))
        assert prompts[0] == prompts[1]

        conn.request("GET", "/v1/status")
        resp = conn.getresponse()
        status = json.loads(resp.read())
        assert resp.status == 200
        assert status["mcp_guard"]["canonical_tools"] is True
        assert status["mcp_guard"]["canonical_tools_applied"] == 2
        assert status["mcp_guard"]["last_tools_count"] == 15
        assert len(status["mcp_guard"]["last_tools_fingerprint"]) == 64
    finally:
        conn.close()
        httpd.shutdown()
        httpd.server_close()
