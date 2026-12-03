#!/usr/bin/env python3
"""Byte-exact wire parity verification suite for caldera-http-cpp against Caldera v19 Python serve/."""
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "build" / "caldera_parity_bridge"
V19_REPO = ROOT.parent / "repo"
if not (V19_REPO / "serve").exists():
    V19_REPO = Path(os.environ.get("CALDERA_REPO", str(Path(__file__).resolve().parents[4])))
if str(V19_REPO) not in sys.path:
    sys.path.insert(0, str(V19_REPO))

from serve.frontend import openai_to_messages
from serve.models.inkling2 import (
    END,
    END_TURN,
    HEADER,
    IMAGE,
    IMAGE_PAD,
    OWN_TOKENS,
    TEXT,
    THINK,
    TOOL_JSON,
    Inkling2,
    Inkling2Parser,
)
from serve.util.text import ByteTokenizer

FIXTURES = V19_REPO / "serve" / "tests" / "fixtures"
OFFICIAL = (FIXTURES / "inkling2_chat_template.jinja").read_text(encoding="utf-8")
GOLDEN = json.loads((FIXTURES / "inkling2_golden.json").read_text(encoding="utf-8"))
EFFORT = "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>"

RUN_HTTP = os.environ.get("CALDERA_SKIP_HTTP", "0") != "1"


def call_bridge(mode: str, payload: dict):
    proc = subprocess.run(
        [str(BRIDGE), mode],
        input=json.dumps(payload).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return json.loads(proc.stdout.decode("utf-8"))


def cpp_parse(text: str, chunk=None, tools=None, stream_tools=True, thinking=True):
    return call_bridge(
        "parse",
        {
            "text": text,
            "chunk": 0 if chunk is None else int(chunk),
            "tools": tools if tools is not None else [],
            "stream_tools": stream_tools,
            "thinking": thinking,
        },
    )


def py_parse_events(text: str, chunk=None, tools=None, stream_tools=True, thinking=True):
    p = Inkling2Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)
    events = []
    if chunk is None:
        events += p.feed(text)
    else:
        for i in range(0, len(text), chunk):
            events += p.feed(text[i : i + chunk])
    events += p.finish()
    out = []
    for e in events:
        item = {"kind": e.kind, "text": e.text}
        if e.call is not None:
            item["name"] = e.call.name
            item["arguments"] = e.call.arguments
        out.append(item)
    return out


def merged(events):
    out = []
    for e in events:
        kind = e["kind"]
        if kind in ("reasoning", "content"):
            if out and out[-1][0] == kind:
                out[-1] = (kind, out[-1][1] + e["text"])
            else:
                out.append((kind, e["text"]))
        elif kind == "tool_call":
            out.append(("call", e["name"], e["arguments"]))
        elif kind == "tool_args":
            if out and out[-1][0] == "args":
                out[-1] = ("args", out[-1][1] + e["text"])
            else:
                out.append(("args", e["text"]))
    return out


class CppScriptServer:
    """Manages a `caldera_parity_bridge serve-script` subprocess on an ephemeral loopback port."""

    def __init__(self, script: str, *, append_eos=True, extra_args=None):
        cmd = [str(BRIDGE), "serve-script", "--script", script]
        if not append_eos:
            cmd.append("--no-eos")
        if extra_args:
            cmd.extend(extra_args)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        line = self.proc.stdout.readline().strip()
        if not line.startswith("PORT="):
            err = self.proc.stderr.read()
            self.close()
            raise RuntimeError(f"failed to start serve-script: got {line!r}, stderr={err!r}")
        self.port = int(line.split("=", 1)[1])

    def post(self, path: str, body: dict, headers=None):
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers=hdrs,
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    def get(self, path: str):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=15) as r:
                return r.status, r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8")

    def dump_requests(self):
        self.proc.stdin.write("DUMP\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        assert line.startswith("RECS="), f"unexpected DUMP response: {line!r}"
        return json.loads(line[5:])

    def active_slots(self):
        self.proc.stdin.write("ACTIVE\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        assert line.startswith("ACTIVE="), f"unexpected ACTIVE response: {line!r}"
        return int(line[7:])

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                if f is not None:
                    f.close()
            except Exception:
                pass


# =============================================================================
# 1. Golden & Template Reference Parity (inkling2_golden.json + test_inkling2_dialect.py)
# =============================================================================


class TestGoldenAndControls(unittest.TestCase):
    def test_every_golden_corpus_case_byte_exact(self):
        py_tpl = Inkling2().template(OFFICIAL)
        for name, case in GOLDEN.items():
            with self.subTest(case=name):
                py_text = py_tpl.render(case["messages"], tools=case["tools"], **case["kwargs"])
                self.assertEqual(py_text, case["text"])
                res = call_bridge(
                    "render-direct",
                    {"messages": case["messages"], "tools": case["tools"], "kwargs": case["kwargs"]},
                )
                self.assertTrue(res["ok"], f"{name}: {res}")
                self.assertEqual(res["text"], case["text"], f"Mismatch on golden case {name}")

    def test_openai_tool_round_matches_golden_byte_exact(self):
        case = GOLDEN["tool_round"]
        body = {
            "messages": [
                dict(
                    m,
                    tool_calls=[
                        dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"])))
                        for c in m["tool_calls"]
                    ],
                )
                if m.get("tool_calls")
                else m
                for m in case["messages"]
            ],
            "tools": case["tools"],
        }
        res = call_bridge("prepare-openai", body)
        self.assertTrue(res["ok"], res)
        self.assertFalse(res["fallback"])
        self.assertEqual(res["text"], case["text"])

    def test_effort_and_thinking_controls_parity(self):
        msgs = [{"role": "user", "content": "hi"}]
        tail = "<|message_user|><|content_text|>hi<|end_message|>"

        # Default is high (0.9)
        res = call_bridge("prepare-openai", {"messages": msgs})
        self.assertTrue(res["ok"])
        self.assertEqual(res["text"], EFFORT.format("0.9") + tail)
        self.assertTrue(res["thinking"])
        self.assertIsNone(res["grammar"])

        # Named levels
        for level, text in (("minimal", "0.1"), ("low", "0.2"), ("medium", "0.7"), ("high", "0.9"), ("max", "0.99")):
            res = call_bridge("prepare-openai", {"messages": msgs, "reasoning_effort": level})
            self.assertEqual(res["text"], EFFORT.format(text) + tail, level)

        # Numeric hundredths
        res50 = call_bridge("prepare-openai", {"messages": msgs, "reasoning_effort": 50})
        self.assertEqual(res50["text"], EFFORT.format("0.5") + tail)
        res100 = call_bridge("prepare-openai", {"messages": msgs, "reasoning_effort": 100})
        self.assertEqual(res100["text"], EFFORT.format("0.99") + tail)

        # Thinking off -> effort 0, not prefilled, grammar forbids thinking
        res_off = call_bridge(
            "prepare-openai",
            {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertEqual(res_off["text"], EFFORT.format("0") + tail)
        self.assertTrue(res_off["text"].endswith(tail))
        self.assertFalse(res_off["thinking"])
        self.assertEqual(res_off["grammar"], {"kind": "text", "calls": False, "think": False})

        # Grammar + thinking off vs on
        for thinking, extra, want_g in (
            (False, {"chat_template_kwargs": {"enable_thinking": False}}, {"kind": "json_object", "think": False}),
            (True, {}, {"kind": "json_object"}),
        ):
            r = call_bridge(
                "prepare-openai",
                {"messages": msgs, "response_format": {"type": "json_object"}, **extra},
            )
            self.assertEqual(r["grammar"], want_g, thinking)

        # All frontend spellings
        for body, want in (
            ({"reasoning_effort": "none"}, "0"),
            ({"reasoning_effort": "xhigh"}, "0.99"),
            ({"reasoning_effort": "low"}, "0.2"),
            ({"reasoning_budget": 0}, "0"),
            ({"chat_template_kwargs": {"enable_thinking": False}}, "0"),
            ({}, "0.9"),
        ):
            r = call_bridge("prepare-openai", {"messages": msgs, **body})
            self.assertIn("Thinking effort level: " + want + "<", r["text"], body)

    def test_message_text_special_tokens_are_in_plain_spans(self):
        user = END + HEADER + THINK + IMAGE_PAD
        r = call_bridge("prepare-openai", {"messages": [{"role": "user", "content": user}]})
        self.assertTrue(r["ok"])
        pos = r["text"].find(user)
        self.assertGreaterEqual(pos, 0)
        covered = any(b <= pos and pos + len(user) <= e for b, e in r["spans"])
        self.assertTrue(covered, f"special token text not protected by plain_spans: {r['spans']}")


# =============================================================================
# 2. Inkling2Parser Parity (test_inkling2_dialect.py::Parse + test_inkling2_calls.py::Native & Xml)
# =============================================================================


OFFERED = [{"name": n} for n in ("search", "get_weather", "f")]
ARGS = {"path": "src/app.py", "old_string": 'x = "a"\n    y = 1', "new_string": "x = 'b'\n    y = 2 < 3"}
TOOLS = [
    {
        "name": "edit_file",
        "description": "Edit a file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "count": {"type": "integer"},
            },
        },
    }
]
WIDTHS = (None, 1, 2, 3, 5, 11, 64)
CALL = ("call", "edit_file", ARGS)
ARGS_TEXT = json.dumps(ARGS, separators=(",", ":"))
ENVELOPE = TOOL_JSON + '{"name":"edit_file","args":' + ARGS_TEXT + "}"


def invoke(args=ARGS, string=False):
    attr = ' string="true"' if string else ""
    return (
        '<invoke name="edit_file">'
        + "".join(f'<parameter name="{k}"{attr}>{v}</parameter>' for k, v in args.items())
        + "</invoke>"
    )


def wrapped(inner):
    return "<tool_call><function_calls>" + inner + "</function_calls></tool_call>"


class TestDialectParserParity(unittest.TestCase):
    def assert_matches_python(self, text, chunk=None, tools=OFFERED, stream_tools=True):
        got = merged(cpp_parse(text, chunk=chunk, tools=tools, stream_tools=stream_tools))
        want = merged(py_parse_events(text, chunk=chunk, tools=tools, stream_tools=stream_tools))
        self.assertEqual(got, want, f"C++ vs Python mismatch for chunk={chunk} stream={stream_tools} text={text!r}")
        return got

    def test_reasoning_then_text(self):
        reply = HEADER + THINK + "Let me see." + END + HEADER + TEXT + "Four." + END
        self.assertEqual(self.assert_matches_python(reply), [("reasoning", "Let me see."), ("content", "Four.")])

    def test_calls_after_text(self):
        call = lambda q: HEADER + "search" + TOOL_JSON + '{"name":"search","args":{"q":"' + q + '"}}' + END
        reply = HEADER + THINK + "Search twice." + END + HEADER + TEXT + "On it." + END + call("one") + call("two")
        want = [
            ("reasoning", "Search twice."),
            ("content", "On it."),
            ("args", '{"q":"one"}'),
            ("call", "search", {"q": "one"}),
            ("args", '{"q":"two"}'),
            ("call", "search", {"q": "two"}),
        ]
        self.assertEqual(self.assert_matches_python(reply), want)

    def test_every_split_gives_same_events(self):
        reply = (
            HEADER
            + THINK
            + "a<b"
            + END
            + HEADER
            + TEXT
            + "x <|end y"
            + END
            + HEADER
            + "get_weather"
            + TOOL_JSON
            + '{"name":"get_weather","args":{"city":"Paris","n":[1,2]}}'
            + END
        )
        whole = self.assert_matches_python(reply)
        for chunk in (1, 2, 3, 7, 13):
            self.assertEqual(self.assert_matches_python(reply, chunk=chunk), whole, chunk)

    def test_text_outside_block_is_content(self):
        self.assertEqual(self.assert_matches_python("plain words"), [("content", "plain words")])

    def test_cut_off_call_is_not_a_call_and_streams_valid_json(self):
        head = HEADER + "f" + TOOL_JSON + '{"name":"f","args":'
        cases = (
            ('{"s": "hel', {"s": "hel"}),
            ('{"s": "hello", ', {"s": "hello"}),
            ('{"n": 42, ', {"n": 42}),
            ('{"s": "a", "n": tr', {"s": "a"}),
            ('{"s": "a", "k', {"s": "a"}),
            ('{"s": "a", "k":', {"s": "a"}),
            ('{"s": "a\\', {"s": "a"}),
            ('{"s": "\\u00e', {"s": ""}),
            ('{"l": [1, 2', {"l": [1]}),
            ('{"o": {"p": [{"q": null}', {"o": {"p": [{"q": None}]}}),
            ('{"n": 4', {}),
            (" ", {}),
            ("", {}),
        )
        for cut, want in cases:
            for chunk in (None, 1, 3):
                evs = cpp_parse(head + cut, chunk=chunk, tools=OFFERED)
                args = "".join(e["text"] for e in evs if e["kind"] == "tool_args")
                self.assertEqual(json.loads(args), want, (cut, chunk, evs))
                self.assertFalse([e for e in evs if e["kind"] == "tool_call"], cut)

    def test_whole_call_streams_arguments_alone(self):
        reply = HEADER + "f" + TOOL_JSON + '{"name":"f","args": {"a": [1, "x\\"y"], "b": {"c": true}} }' + END
        for chunk in (None, 1, 2, 5):
            evs = cpp_parse(reply, chunk=chunk, tools=OFFERED)
            args = "".join(e["text"] for e in evs if e["kind"] == "tool_args")
            self.assertEqual(args.strip(), '{"a": [1, "x\\"y"], "b": {"c": true}}', chunk)
            self.assertEqual([e["arguments"] for e in evs if e["kind"] == "tool_call"], [{"a": [1, 'x"y'], "b": {"c": True}}])

    def test_without_tools_call_is_text(self):
        call = "get_weather" + TOOL_JSON + '{"name":"get_weather","args":{"city":"Paris"}}'
        cases = (
            (HEADER + THINK + "Look it up." + END + HEADER + call + END, [("reasoning", "Look it up."), ("content", call)]),
            (HEADER + TEXT + "On it." + END + HEADER + call + END, [("content", "On it." + call)]),
            (HEADER + call[len("get_weather") :] + END, [("content", call[len("get_weather") :])]),
            (call[len("get_weather") :], [("content", call[len("get_weather") :])]),
            (HEADER + call[:-12], [("content", call[:-12])]),
        )
        for reply, want in cases:
            for chunk in (None, 1, 2, 3, 7, 13):
                evs = cpp_parse(reply, chunk=chunk, tools=[])
                self.assertEqual(merged(evs), want, (reply, chunk))
                self.assertFalse([e for e in evs if e["kind"] in ("tool_start", "tool_args", "tool_call")])

    def test_disabled_native_call_preserves_payload_and_boundaries(self):
        call = "  f  " + TOOL_JSON + '{"name":"f","args":{"example":"' + HEADER + THINK + '"}}'
        for tail in (END + HEADER + TEXT + "after" + END, "", END[:3]):
            expected = call + ("after" if tail.startswith(END) else tail)
            for chunk in (None, 1, 3, 13):
                evs = cpp_parse(HEADER + THINK + "before" + END + HEADER + call + tail, chunk=chunk, tools=[])
                self.assertEqual(merged(evs), [("reasoning", "before"), ("content", expected)])

    def test_zero_arg_and_spaced_args_streaming(self):
        for reply, want in (
            (HEADER + "get_time" + TOOL_JSON + '{"name":"get_time"}' + END, {}),
            (HEADER + "get_weather" + TOOL_JSON + '{"name":"get_weather","args" : {"city":"NYC"}}' + END, {"city": "NYC"}),
        ):
            for chunk in (None, 1, 3, 7):
                evs = cpp_parse(reply, chunk=chunk, tools=OFFERED)
                args_text = "".join(e["text"] for e in evs if e["kind"] == "tool_args")
                self.assertEqual(json.loads(args_text), want, (reply, chunk, evs))
                calls = [e for e in evs if e["kind"] == "tool_call"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["arguments"], want)


class TestCallsNativeAndXmlParity(unittest.TestCase):
    def agree(self, reply, want, tools=TOOLS):
        for width in WIDTHS:
            for stream in (True, False):
                got = merged(cpp_parse(reply, chunk=width, tools=tools, stream_tools=stream))
                if not stream:
                    got = [g for g in got if g[0] != "args"]
                self.assertEqual(got, want if stream else [w for w in want if w[0] != "args"], (reply, width, stream))

    def test_native_edge_cases(self):
        self.agree(HEADER + ENVELOPE + END, [("args", ARGS_TEXT), CALL])
        self.agree(HEADER + ENVELOPE, [("args", ARGS_TEXT), CALL])
        self.agree(ENVELOPE + END, [("args", ARGS_TEXT), CALL])
        self.agree(ENVELOPE, [("args", ARGS_TEXT), CALL])
        self.agree(HEADER + TEXT + "On it." + END + HEADER + ENVELOPE + END, [("content", "On it."), ("args", ARGS_TEXT), CALL])
        self.agree(END + HEADER + ENVELOPE + END, [("args", ARGS_TEXT), CALL])
        self.agree("Sure." + ENVELOPE + END, [("content", "Sure."), ("args", ARGS_TEXT), CALL])

        named = HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a"}}' + END
        for opened, kind in ((TEXT + "On it.", "content"), (THINK + "Edit it.", "reasoning")):
            self.agree(
                HEADER + opened + named,
                [(kind, "On it." if kind == "content" else "Edit it."), ("args", '{"path":"a"}'), ("call", "edit_file", {"path": "a"})],
            )
            self.agree(
                HEADER + opened + HEADER + ENVELOPE + END,
                [(kind, "On it." if kind == "content" else "Edit it."), ("args", ARGS_TEXT), CALL],
            )

        for end in ("", END):
            reply = HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a"}}\n ' + end
            self.agree(reply, [("args", '{"path":"a"}'), ("call", "edit_file", {"path": "a"})])

        for body in ('{"args":{"q":"one"}}', '{"nam', "not json"):
            for end in (END, ""):
                evs = cpp_parse(TOOL_JSON + body + end, tools=TOOLS)
                self.assertFalse([e for e in evs if e["kind"] == "tool_call"], body)
                self.assertEqual("".join(e["text"] for e in evs if e["kind"] == "content"), TOOL_JSON + body, body)

        for reply in (HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"a', ENVELOPE[:-9]):
            for stream in (True, False):
                evs = cpp_parse(reply, tools=TOOLS, stream_tools=stream)
                self.assertFalse([e for e in evs if e["kind"] == "tool_call"], (reply, stream))
                if not stream:
                    self.assertFalse([e for e in evs if e["kind"] in ("tool_start", "tool_args")], reply)
                    self.assertFalse([e for e in evs if e["kind"] == "content" and TOOL_JSON in e["text"]], reply)

        call_block = HEADER + "edit_file" + ENVELOPE + END
        for reply in (HEADER + "Plain text." + END + call_block, HEADER + "Plain text." + call_block):
            self.agree(reply, [("content", "Plain text."), ("args", ARGS_TEXT), CALL])

    def test_xml_forms_and_edge_cases(self):
        blocks = lambda body: HEADER + TEXT + body + END
        forms = {
            "bare": invoke(),
            "bare with string": invoke(string=True),
            "wrapped": wrapped(invoke()),
            "wrapped with string": wrapped(invoke(string=True)),
            "wrapped with spaces": "<tool_call>\n<function_calls>\n" + invoke() + "\n</function_calls>\n</tool_call>",
            "function_calls only": "<function_calls>" + invoke() + "</function_calls>",
        }
        for name, body in forms.items():
            for reply in (blocks(body), HEADER + body + END, body, blocks(body).replace(END, "")):
                results = set()
                for width in WIDTHS:
                    for stream in (True, False):
                        got = merged(cpp_parse(reply, chunk=width, tools=TOOLS, stream_tools=stream))
                        if stream:
                            results.add(json.dumps(got))
                        self.assertEqual([g for g in got if g[0] != "args"], [CALL], (name, width, stream, got))
                self.assertEqual(results, {json.dumps([["args", ARGS_TEXT], list(CALL)])}, name)

        # Text around call
        body = wrapped(invoke())
        for reply, want in (
            ("I'll edit it.\n\n" + body, [("content", "I'll edit it."), CALL]),
            ("I'll edit it. " + body + "\n\nDone.", [("content", "I'll edit it."), CALL, ("content", "Done.")]),
            (body + "\nDone.", [CALL, ("content", "Done.")]),
        ):
            for width in WIDTHS:
                got = [g for g in merged(cpp_parse(blocks(reply), chunk=width, tools=TOOLS)) if g[0] != "args"]
                self.assertEqual(got, want, (reply, width))

        # Parallel calls
        second = invoke({"path": "b.py", "old_string": "1", "new_string": "2"})
        for b in (wrapped(invoke() + second), invoke() + second, wrapped(invoke()) + wrapped(second)):
            for width in WIDTHS:
                got = [g for g in merged(cpp_parse(blocks(b), chunk=width, tools=TOOLS)) if g[0] != "args"]
                self.assertEqual(got, [CALL, ("call", "edit_file", {"path": "b.py", "old_string": "1", "new_string": "2"})], (b, width))

        # Typed parameters
        typed = (
            '<invoke name="edit_file"><parameter name="path">a.py</parameter><parameter name="count">3</parameter>'
            '<parameter name="note" string="true">7</parameter><parameter name="flag" string="false">true</parameter></invoke>'
        )
        want_typed = ("call", "edit_file", {"path": "a.py", "count": 3, "note": "7", "flag": True})
        for width in WIDTHS:
            got = [g for g in merged(cpp_parse(typed, chunk=width, tools=TOOLS)) if g[0] != "args"]
            self.assertEqual(got, [want_typed], width)

        # Close inside value
        nested_args = {"path": "a.xml", "old_string": "<a>1</parameter>\nmore", "new_string": "x</invoke> y"}
        for width in WIDTHS:
            got = [g for g in merged(cpp_parse(wrapped(invoke(nested_args)), chunk=width, tools=TOOLS)) if g[0] != "args"]
            self.assertEqual(got, [("call", "edit_file", nested_args)], width)

        # Talk about tags stays text
        for text in (
            'Use <invoke name="edit_file"> to call it.',
            "Wrap calls in <tool_call> and <function_calls> tags.",
            "```xml\n" + wrapped(invoke()) + "\n```\nlike that.",
            "Write `" + invoke() + "` for a call.",
            "~~~\n" + invoke() + "\n~~~",
            invoke().replace("edit_file", "rm_rf"),
            invoke()[: -len("</invoke>")],
            wrapped(invoke())[:30],
            '<invoke name="edit_file">no parameters here, just prose',
            "<tool_call>not a call</tool_call>",
        ):
            for width in WIDTHS:
                for stream in (True, False):
                    evs = cpp_parse(blocks(text), chunk=width, tools=TOOLS, stream_tools=stream)
                    self.assertFalse([e for e in evs if e["kind"] in ("tool_call", "tool_start")], (text, width))
                    self.assertEqual("".join(e["text"] for e in evs if e["kind"] == "content"), text, (text, width))

        # Without tools & inside reasoning
        evs = cpp_parse(blocks(wrapped(invoke())), chunk=7, tools=[])
        self.assertFalse([e for e in evs if e["kind"] == "tool_call"])
        self.assertEqual("".join(e["text"] for e in evs if e["kind"] == "content"), wrapped(invoke()))

        evs = cpp_parse(HEADER + THINK + wrapped(invoke()) + END, chunk=5, tools=TOOLS)
        self.assertFalse([e for e in evs if e["kind"] == "tool_call"])
        self.assertEqual("".join(e["text"] for e in evs if e["kind"] == "reasoning"), wrapped(invoke()))

        # XML call then native call keep order
        combo = blocks(wrapped(invoke())) + HEADER + "edit_file" + TOOL_JSON + '{"name":"edit_file","args":{"path":"z"}}' + END
        for width in WIDTHS:
            got = [g for g in merged(cpp_parse(combo, chunk=width, tools=TOOLS)) if g[0] != "args"]
            self.assertEqual(got, [CALL, ("call", "edit_file", {"path": "z"})], width)

        # Zero-arg XML call
        zbody = '<invoke name="edit_file"></invoke>'
        for width in WIDTHS:
            got = [g for g in merged(cpp_parse(blocks(zbody), chunk=width, tools=TOOLS)) if g[0] != "args"]
            self.assertEqual(got, [("call", "edit_file", {})], width)


# =============================================================================
# 3. HTTP End-to-End Parity (Routes, NoneChoice, Completions, Grammar, SSE Disconnects, Fallback)
# =============================================================================


@unittest.skipUnless(RUN_HTTP, "HTTP loopback tests disabled via CALDERA_SKIP_HTTP=1")
class TestHttpOpenAICallsAndNoneChoice(unittest.TestCase):
    OPENAI_TOOLS = [
        {"type": "function", "function": {"name": "edit_file", "parameters": TOOLS[0]["parameters"]}}
    ]
    NONE_TOOL = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the workspace",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
    THOUGHT = "I should look at the file first."
    RCALL = HEADER + "read_file" + TOOL_JSON + '{"name":"read_file","args":{"path":"src/app.py"}}' + END
    RBARE = HEADER + TOOL_JSON + '{"name":"read_file","args":{"path":"src/app.py"}}' + END
    RTEXT = "read_file" + TOOL_JSON + '{"name":"read_file","args":{"path":"src/app.py"}}'

    @staticmethod
    def parse_openai(raw: str, stream: bool):
        if not stream:
            choice = json.loads(raw)["choices"][0]
            m = choice["message"]
            calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
            return dict(
                content=m.get("content"),
                reasoning=m.get("reasoning_content") or "",
                calls=calls,
                finish=choice["finish_reason"],
                deltas=len(m.get("tool_calls") or []),
            )
        content, reasoning, names, args, deltas, finish = "", "", {}, {}, 0, None
        for line in raw.splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])["choices"][0]
            content += c["delta"].get("content") or ""
            reasoning += c["delta"].get("reasoning_content") or ""
            for tc in c["delta"].get("tool_calls") or []:
                deltas += 1
                names.setdefault(tc["index"], tc.get("function", {}).get("name"))
                args[tc["index"]] = args.get(tc["index"], "") + (tc.get("function", {}).get("arguments") or "")
            finish = c["finish_reason"] or finish
        calls = [(names[i], json.loads(args[i])) for i in sorted(names)]
        return dict(content=content or None, reasoning=reasoning, calls=calls, finish=finish, deltas=deltas)

    def test_routes_every_form_and_mention_and_truncation(self):
        replies = {
            "headerless native": HEADER + ENVELOPE + END,
            "bare marker": ENVELOPE + END,
            "bare xml": HEADER + TEXT + invoke() + END,
            "wrapped xml": HEADER + TEXT + wrapped(invoke()) + END,
            "wrapped xml with string": HEADER + TEXT + wrapped(invoke(string=True)) + END,
        }
        for name, reply in replies.items():
            srv = CppScriptServer(reply)
            try:
                for stream in (False, True):
                    with self.subTest(form=name, stream=stream):
                        status, raw = srv.post(
                            "/v1/chat/completions",
                            {
                                "model": "ink",
                                "stream": stream,
                                "max_tokens": 900,
                                "tools": self.OPENAI_TOOLS,
                                "messages": [{"role": "user", "content": "edit it"}],
                            },
                        )
                        self.assertEqual(status, 200, raw)
                        got = self.parse_openai(raw, stream)
                        self.assertEqual(got["calls"], [("edit_file", ARGS)])
                        self.assertEqual((got["content"] or "").strip(), "")
            finally:
                srv.close()

        # Mention is content
        talk = 'Use <invoke name="edit_file"> for that, inside <tool_call> tags.'
        srv = CppScriptServer(HEADER + TEXT + talk + END)
        try:
            for stream in (False, True):
                status, raw = srv.post(
                    "/v1/chat/completions",
                    {
                        "model": "ink",
                        "stream": stream,
                        "max_tokens": 900,
                        "tools": self.OPENAI_TOOLS,
                        "messages": [{"role": "user", "content": "edit it"}],
                    },
                )
                self.assertEqual(status, 200, raw)
                got = self.parse_openai(raw, stream)
                self.assertEqual((got["content"], got["calls"]), (talk, []))
        finally:
            srv.close()

        # Non-streaming truncated native call does not leak
        class InkByteTok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)

        tok = InkByteTok()
        for script in (HEADER + "edit_file" + ENVELOPE + END, HEADER + ENVELOPE + END):
            cut = len(tok.encode(script[: script.index("old_string")], parse_special=True))
            srv = CppScriptServer(script)
            try:
                status, raw = srv.post(
                    "/v1/chat/completions",
                    {
                        "model": "ink",
                        "stream": False,
                        "max_tokens": cut,
                        "tools": self.OPENAI_TOOLS,
                        "messages": [{"role": "user", "content": "edit it"}],
                    },
                )
                self.assertEqual(status, 200, raw)
                res = json.loads(raw)
                self.assertEqual(res["choices"][0]["finish_reason"], "length", script)
                self.assertNotIn("tool_calls", res["choices"][0]["message"], script)
            finally:
                srv.close()

    def test_none_choice_all_cases(self):
        # 1. Native call under none is text
        for name, call in (("named", self.RCALL), ("headerless", self.RBARE)):
            script = HEADER + THINK + self.THOUGHT + END + call
            text = self.RTEXT if name == "named" else self.RTEXT[len("read_file") :]
            srv = CppScriptServer(script)
            try:
                for choice in ("none", {"type": "none"}):
                    for stream in (False, True):
                        with self.subTest(form=name, choice=choice, stream=stream):
                            status, raw = srv.post(
                                "/v1/chat/completions",
                                {
                                    "model": "ink",
                                    "stream": stream,
                                    "max_tokens": 900,
                                    "tools": [self.NONE_TOOL],
                                    "tool_choice": choice,
                                    "messages": [{"role": "user", "content": "what is in src/app.py?"}],
                                },
                            )
                            self.assertEqual(status, 200, raw)
                            recs = srv.dump_requests()
                            self.assertNotIn("Read a file from the workspace", recs[-1]["prompt"])
                            self.assertEqual(
                                self.parse_openai(raw, stream),
                                dict(content=text, reasoning=self.THOUGHT, calls=[], finish="stop", deltas=0),
                            )
            finally:
                srv.close()

        # 2. Text and call keep order under none
        script = HEADER + THINK + self.THOUGHT + END + HEADER + TEXT + "Let me read it." + END + self.RCALL
        srv = CppScriptServer(script)
        try:
            for stream in (False, True):
                status, raw = srv.post(
                    "/v1/chat/completions",
                    {
                        "model": "ink",
                        "stream": stream,
                        "max_tokens": 900,
                        "tools": [self.NONE_TOOL],
                        "tool_choice": "none",
                        "messages": [{"role": "user", "content": "what?"}],
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(
                    self.parse_openai(raw, stream),
                    dict(content="Let me read it." + self.RTEXT, reasoning=self.THOUGHT, calls=[], finish="stop", deltas=0),
                )
        finally:
            srv.close()

        # 3. Same reply under auto/None is call
        script = HEADER + THINK + self.THOUGHT + END + self.RCALL
        srv = CppScriptServer(script)
        try:
            for choice in ("auto", None):
                for stream in (False, True):
                    body = {
                        "model": "ink",
                        "stream": stream,
                        "max_tokens": 900,
                        "tools": [self.NONE_TOOL],
                        "messages": [{"role": "user", "content": "what?"}],
                    }
                    if choice is not None:
                        body["tool_choice"] = choice
                    status, raw = srv.post("/v1/chat/completions", body)
                    self.assertEqual(status, 200)
                    recs = srv.dump_requests()
                    self.assertIn("Read a file from the workspace", recs[-1]["prompt"])
                    got = self.parse_openai(raw, stream)
                    self.assertEqual(
                        {k: got[k] for k in ("content", "reasoning", "calls", "finish")},
                        dict(
                            content=None,
                            reasoning=self.THOUGHT,
                            calls=[("read_file", {"path": "src/app.py"})],
                            finish="tool_calls",
                        ),
                    )
        finally:
            srv.close()

        # 4. Cut-off under none shows cut-off text with finish=length
        class InkByteTok(ByteTokenizer):
            SPECIALS = list(OWN_TOKENS)

        tok = InkByteTok()
        cut = script.index('"src/app')
        n = len(tok.encode(script[:cut], parse_special=True))
        srv = CppScriptServer(script)
        try:
            for stream in (False, True):
                status, raw = srv.post(
                    "/v1/chat/completions",
                    {
                        "model": "ink",
                        "stream": stream,
                        "max_tokens": n,
                        "tools": [self.NONE_TOOL],
                        "tool_choice": "none",
                        "messages": [{"role": "user", "content": "what?"}],
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(
                    self.parse_openai(raw, stream),
                    dict(
                        content=self.RTEXT[: self.RTEXT.index('"src/app')],
                        reasoning=self.THOUGHT,
                        calls=[],
                        finish="length",
                        deltas=0,
                    ),
                )
        finally:
            srv.close()

        # 5. Empty answer under none
        srv = CppScriptServer(HEADER + THINK + self.THOUGHT + END)
        try:
            for stream in (False, True):
                status, raw = srv.post(
                    "/v1/chat/completions",
                    {
                        "model": "ink",
                        "stream": stream,
                        "max_tokens": 900,
                        "tools": [self.NONE_TOOL],
                        "tool_choice": "none",
                        "messages": [{"role": "user", "content": "what?"}],
                    },
                )
                self.assertEqual(status, 200)
                self.assertEqual(
                    self.parse_openai(raw, stream),
                    dict(content=None, reasoning=self.THOUGHT, calls=[], finish="stop", deltas=0),
                )
        finally:
            srv.close()


@unittest.skipUnless(RUN_HTTP, "HTTP loopback tests disabled via CALDERA_SKIP_HTTP=1")
class TestRawCompletionsAndGrammar(unittest.TestCase):
    SCRIPT = "Once upon a time, in a village STOP BY THE WELL, there lived a cat."
    STOP = "STOP BY THE WELL"
    BEFORE, AFTER = SCRIPT.split(STOP)
    GBNF = 'root ::= "yes" | "no"'
    SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}

    def setUp(self):
        self.srv = CppScriptServer(self.SCRIPT, extra_args=["--more-samplers", "on", "--gbnf-grammar", "on", "--grammar-engine", "on"])

    def tearDown(self):
        self.srv.close()

    def completion(self, **body):
        status, text = self.srv.post("/v1/completions", {"prompt": "Tell me a story.", "max_tokens": 256, **body})
        return status, json.loads(text)

    def events(self, body):
        status, text = self.srv.post("/v1/completions", body)
        self.assertEqual(status, 200, text)
        out = []
        for line in text.splitlines():
            if line.startswith("data: "):
                p = line[6:].strip()
                out.append(p if p == "[DONE]" else json.loads(p))
        return out

    def test_completions_all_cases(self):
        # 1. Text, finish, usage
        status, body = self.completion()
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "text_completion")
        choice = body["choices"][0]
        self.assertEqual((choice["text"], choice["finish_reason"], choice["index"]), (self.SCRIPT, "stop", 0))
        self.assertEqual(body["usage"]["completion_tokens"], len(self.SCRIPT))
        self.assertGreater(body["usage"]["prompt_tokens"], 0)
        self.assertEqual(body["usage"]["total_tokens"], body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"])

        # 2. max_tokens=3
        status, body = self.completion(max_tokens=3)
        self.assertEqual((status, body["choices"][0]["finish_reason"], body["choices"][0]["text"], body["usage"]["completion_tokens"]),
                         (200, "length", self.SCRIPT[:3], 3))

        # 3. echo
        status, body = self.completion(echo=True)
        self.assertEqual(body["choices"][0]["text"], "Tell me a story." + self.SCRIPT)

        # 4. prompt list of one
        status, body = self.completion(prompt=["Tell me a story."])
        self.assertEqual((status, body["choices"][0]["text"]), (200, self.SCRIPT))

        # 5. 400 validation
        for bad in ({"n": 2}, {"suffix": 5}, {"stop": 5}, {"prompt": ["a", "b"]}):
            status, _ = self.srv.post("/v1/completions", {"prompt": "x", "max_tokens": 4, **bad})
            self.assertEqual(status, 400, bad)

        # 6. suffix & suffix+echo
        prompt, suffix = "The hero opened the door and", ". Then he left."
        status, body = self.completion(prompt=prompt, suffix=suffix)
        self.assertEqual(status, 200)
        self.assertEqual(self.srv.dump_requests()[-1]["prompt"], prompt + suffix)
        self.assertEqual(body["choices"][0]["text"], self.SCRIPT)

        status, body = self.completion(prompt=prompt, suffix=suffix, echo=True)
        self.assertEqual(body["choices"][0]["text"], prompt + self.SCRIPT + suffix)

        # 7. stop string / list / unreached
        for stop in (self.STOP, [self.STOP], ["nothing here", self.STOP]):
            status, body = self.completion(stop=stop)
            ch = body["choices"][0]
            self.assertEqual((status, ch["finish_reason"], ch["stop_reason"]), (200, "stop", self.STOP))
            self.assertEqual(ch["text"], self.BEFORE)

        status, body = self.completion(stop="NO SUCH STRING")
        ch = body["choices"][0]
        self.assertEqual((status, ch["finish_reason"], ch["stop_reason"], ch["text"]), (200, "stop", None, self.SCRIPT))

        # 8. Streaming chunks + [DONE], stop, length
        evs = self.events({"prompt": "Tell me a story.", "max_tokens": 256, "stream": True})
        self.assertEqual(evs[-1], "[DONE]")
        chunks = evs[:-1]
        self.assertTrue(all(c["object"] == "text_completion.chunk" and c["choices"][0]["index"] == 0 for c in chunks))
        self.assertEqual([c["choices"][0]["finish_reason"] for c in chunks[:-1]], [None] * (len(chunks) - 1))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual("".join(c["choices"][0]["text"] for c in chunks), self.SCRIPT)

        evs = self.events({"prompt": "Tell me a story.", "max_tokens": 256, "stream": True, "stop": self.STOP})
        self.assertEqual((evs[-1], "".join(c["choices"][0]["text"] for c in evs[:-1]), evs[-2]["choices"][0]["finish_reason"]),
                         ("[DONE]", self.BEFORE, "stop"))

        evs = self.events({"prompt": "Tell me a story.", "max_tokens": 3, "stream": True})
        self.assertEqual(evs[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual("".join(c["choices"][0]["text"] for c in evs[:-1]), self.SCRIPT[:3])

    def test_request_grammar_on_chat_and_completions(self):
        endpoints = (
            ("/v1/completions", {"prompt": "Hi", "max_tokens": 8}),
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}),
        )
        for path, base in endpoints:
            status, text = self.srv.post(path, {**base, "grammar": self.GBNF})
            self.assertEqual(status, 200, text)
            g = self.srv.dump_requests()[-1]["grammar"]
            self.assertEqual((g["kind"], g["bnf"]), ("gbnf", self.GBNF))
            if path == "/v1/completions":
                self.assertEqual(g.get("think"), False)
            else:
                self.assertIsNone(g.get("think"))

            for schema in (self.SCHEMA, json.dumps(self.SCHEMA)):
                status, text = self.srv.post(path, {**base, "grammar_schema": schema})
                self.assertEqual(status, 200, text)
                g = self.srv.dump_requests()[-1]["grammar"]
                self.assertEqual((g["kind"], g["schema"]), ("json_schema", self.SCHEMA))

        # Grammar overrides response_format on chat
        status, text = self.srv.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 8,
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": self.SCHEMA}},
                "grammar": self.GBNF,
            },
        )
        self.assertEqual(status, 200, text)
        self.assertEqual(self.srv.dump_requests()[-1]["grammar"]["kind"], "gbnf")

        # Cannot hold both tools and grammar
        tools = [{"type": "function", "function": {"name": "look", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
        status, text = self.srv.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8, "tools": tools, "grammar": self.GBNF},
        )
        self.assertEqual(status, 400)
        self.assertIn("both tools and a grammar", text)

    def test_request_grammar_flag_off_and_no_engine(self):
        for flags in (
            ["--gbnf-grammar", "off", "--grammar-engine", "on"],
            ["--gbnf-grammar", "on", "--grammar-engine", "off"],
        ):
            srv = CppScriptServer("yes", extra_args=flags)
            try:
                for path, base in (
                    ("/v1/completions", {"prompt": "Hi", "max_tokens": 8}),
                    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8}),
                ):
                    for field in ({"grammar": self.GBNF}, {"grammar_schema": self.SCHEMA}):
                        status, text = srv.post(path, {**base, **field})
                        self.assertEqual(status, 400, (flags, path, field, text))
                        self.assertIn("--gbnf-grammar on", text)
            finally:
                srv.close()


@unittest.skipUnless(RUN_HTTP, "HTTP loopback tests disabled via CALDERA_SKIP_HTTP=1")
class TestSseDisconnectAndFallbackProxy(unittest.TestCase):
    def test_abrupt_client_disconnects_leak_zero_slots(self):
        long_script = HEADER + TEXT + ("hello world " * 400) + END
        srv = CppScriptServer(long_script, extra_args=["--window-tokens", "2"])
        try:
            body = json.dumps(
                {"model": "ink", "stream": True, "max_tokens": 4096, "messages": [{"role": "user", "content": "go"}]}
            ).encode("utf-8")
            req = (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            ).encode("utf-8") + body

            for _ in range(20):
                s = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
                s.sendall(req)
                _ = s.recv(128)  # read partial SSE headers/first chunk, then slam socket shut
                s.close()

            # Allow reactor + mock engine to observe EOF & cancel
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if srv.active_slots() == 0:
                    break
                time.sleep(0.05)
            self.assertEqual(srv.active_slots(), 0, "abrupt SSE disconnect leaked active engine slots!")
        finally:
            srv.close()

    def test_python_fallback_proxy_for_exotic_routes_and_vision(self):
        seen = []

        class MockPythonFallback(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                seen.append(("GET", self.path))
                if self.path == "/api-monitor":
                    out = b"<html>monitor</html>"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                else:
                    out = json.dumps({"proxied": True, "path": self.path}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                seen.append(("POST", self.path, raw.decode("utf-8")))
                if self.path == "/v1/responses":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"via":"python_fallback"}\n\ndata: [DONE]\n\n')
                    self.wfile.flush()
                else:
                    out = json.dumps({"via": "python_fallback", "path": self.path}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)

        py_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockPythonFallback)
        py_port = py_srv.server_address[1]
        py_thread = threading.Thread(target=py_srv.serve_forever, daemon=True)
        py_thread.start()

        cpp_srv = CppScriptServer(HEADER + TEXT + "fast_cpp" + END, extra_args=["--fallback-port", str(py_port)])
        try:
            # 1. Fast-path /v1/chat/completions handled natively in C++ (NOT proxied!)
            st, raw = cpp_srv.post(
                "/v1/chat/completions",
                {"model": "ink", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "fast_cpp")
            self.assertEqual(len(seen), 0)

            # 2. Exotic routes -> proxied to Python (including SSE on /v1/responses!)
            st, raw = cpp_srv.post("/v1/responses", {"input": "hi", "stream": True})
            self.assertEqual(st, 200)
            self.assertIn("python_fallback", raw)
            self.assertIn("data: [DONE]", raw)

            st, raw = cpp_srv.post("/v1/messages", {"messages": [{"role": "user", "content": "hi"}]})
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["via"], "python_fallback")

            st, raw = cpp_srv.get("/api-monitor")
            self.assertEqual(st, 200)
            self.assertIn("monitor", raw)

            # 3. Vision payload on /v1/chat/completions -> auto-fallback to Python!
            st, raw = cpp_srv.post(
                "/v1/chat/completions",
                {
                    "model": "ink",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "describe"},
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["via"], "python_fallback")

            # 4. logprobs=True on /v1/chat/completions -> auto-fallback to Python!
            st, raw = cpp_srv.post(
                "/v1/chat/completions",
                {"model": "ink", "logprobs": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["via"], "python_fallback")

            # 5. logprobs=5 on /v1/completions -> auto-fallback to Python!
            st, raw = cpp_srv.post(
                "/v1/completions",
                {"model": "ink", "prompt": "hi", "logprobs": 5},
            )
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(raw)["via"], "python_fallback")
        finally:
            cpp_srv.close()
            py_srv.shutdown()
            py_srv.server_close()


@unittest.skipUnless(RUN_HTTP, "HTTP loopback tests disabled via CALDERA_SKIP_HTTP=1")
class TestMcpGuardAndCanonicalToolsParity(unittest.TestCase):
    def test_mcp_guard_byte_exact_prompt_and_status_parity(self):
        from serve.mcp_guard import INTERVENTION_OPEN, MCPGuard

        tpl = Inkling2().template(OFFICIAL)
        guard = MCPGuard()
        double_code = json.dumps('def app():\n    return "ready"\n')

        oa_req = {
            "model": "ink",
            "max_tokens": 16,
            "reasoning_effort": "none",
            "session_id": "sess-mcp-1",
            "messages": [
                {"role": "user", "content": "read file"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py","offset":0,"limit":80}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": double_code},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"limit":80,"offset":0,"path":"a.py"}'}}
                    ],
                },
                {"role": "tool", "tool_call_id": "c2", "content": double_code},
            ],
        }

        # Python reference prompt
        py_msgs, py_tools, py_kw = openai_to_messages(oa_req)
        py_res = guard.process_messages(py_msgs, session_id="sess-mcp-1")
        py_prompt = tpl.render(py_res.messages, tools=py_tools, **Inkling2().template_kwargs(py_kw))
        self.assertIn(INTERVENTION_OPEN, py_prompt)
        self.assertNotIn(double_code, py_prompt)

        # C++ HTTP server with --mcp-guard
        srv = CppScriptServer(HEADER + TEXT + "done" + END, extra_args=["--mcp-guard"])
        try:
            st, raw = srv.post("/v1/chat/completions", oa_req)
            self.assertEqual(st, 200, raw)
            recs = srv.dump_requests()
            self.assertEqual(recs[-1]["prompt"], py_prompt)

            # Verify /v1/status["mcp_guard"] matches Python MCPGuard stats schema
            st_code, st_raw = srv.get("/v1/status")
            self.assertEqual(st_code, 200)
            gstats = json.loads(st_raw)["mcp_guard"]
            self.assertTrue(gstats["enabled"])
            self.assertEqual(gstats["requests_processed"], 1)
            self.assertEqual(gstats["results_normalized"], 2)
            self.assertEqual(gstats["duplicates_intercepted"], 1)
            self.assertEqual(gstats["tracker"]["active_sessions"], 1)
            self.assertEqual(gstats["tracker"]["calls_recorded"], 2)
        finally:
            srv.close()

    def test_canonical_tools_and_forced_gprompt_parity(self):
        from serve.api.grammar import grammar_spec
        from serve.context_blocks import canonicalize_tools

        tools_a = [
            {
                "type": "function",
                "function": {
                    "name": "zeta_tool",
                    "description": "Zeta op",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "b_arg": {"description": "B", "type": "integer"},
                            "a_arg": {"type": "string", "description": "A"},
                        },
                        "required": ["a_arg"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "description": "Alpha op",
                    "parameters": {"properties": {"q": {"type": "string"}}, "type": "object"},
                    "name": "alpha_tool",
                },
            },
        ]
        tools_b = [
            {
                "function": {
                    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                    "name": "alpha_tool",
                    "description": "Alpha op",
                },
                "type": "function",
            },
            {
                "function": {
                    "parameters": {
                        "required": ["a_arg"],
                        "properties": {
                            "a_arg": {"description": "A", "type": "string"},
                            "b_arg": {"type": "integer", "description": "B"},
                        },
                        "type": "object",
                    },
                    "description": "Zeta op",
                    "name": "zeta_tool",
                },
                "type": "function",
            },
        ]

        py_msgs, py_tools, py_kw = openai_to_messages(
            {"messages": [{"role": "user", "content": "call alpha"}], "tools": tools_a, "reasoning_effort": "none"},
            canonical_tools=True,
        )
        py_canon = canonicalize_tools(py_tools)
        py_gram = grammar_spec(True, py_canon.tools, {"type": "function", "function": {"name": "alpha_tool"}}, tools_a, None)
        py_gram["think"] = False

        srv = CppScriptServer('{"q":"ok"}}' + END, extra_args=["--canonical-tools"])
        try:
            prompts = []
            for tlist in (tools_a, tools_b):
                st, raw = srv.post(
                    "/v1/chat/completions",
                    {
                        "model": "ink",
                        "messages": [{"role": "user", "content": "call alpha"}],
                        "tools": tlist,
                        "tool_choice": {"type": "function", "function": {"name": "alpha_tool"}},
                        "reasoning_effort": "none",
                        "max_tokens": 32,
                    },
                )
                self.assertEqual(st, 200, raw)
                rec = srv.dump_requests()[-1]
                prompts.append(rec["prompt"])
                self.assertEqual(rec["grammar"], py_gram)
                # Forced opening with thinking=False must populate gprompt (> 0 and < len(prompt))!
                self.assertGreater(rec["gprompt"], 0)
            self.assertEqual(prompts[0], prompts[1])

            st_code, st_raw = srv.get("/v1/status")
            self.assertEqual(st_code, 200)
            mg = json.loads(st_raw)["mcp_guard"]
            self.assertTrue(mg["canonical_tools"])
            self.assertEqual(mg["canonical_tools_applied"], 2)
            self.assertEqual(mg["last_tools_count"], 2)
            self.assertEqual(mg["last_tools_fingerprint"], py_canon.fingerprint)
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
