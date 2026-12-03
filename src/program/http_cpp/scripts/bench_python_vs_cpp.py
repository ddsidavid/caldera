import os
#!/usr/bin/env python3
"""Apples-to-apples local Mac CPU host-overhead comparison:
Caldera v19 Python frontend (json.loads + openai_to_messages + Jinja2 Inkling-2 render + single-thread overhead)
vs Caldera Stage B caldera-http-cpp (full HTTP + SIMD JSON + Native Inkling-2 + Parallel 200K BPE + SSE).
Read-only import of caldera-v19-20261201/repo/serve/.
"""
import json
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V19_REPO = ROOT.parent / "repo"
if not (V19_REPO / "serve").exists():
    V19_REPO = Path(os.environ.get("CALDERA_REPO", str(Path(__file__).resolve().parents[4])))
if str(V19_REPO) not in sys.path:
    sys.path.insert(0, str(V19_REPO))

from serve.frontend import openai_to_messages
from serve.models.inkling2 import Inkling2

OFFICIAL = (V19_REPO / "serve" / "tests" / "fixtures" / "inkling2_chat_template.jinja").read_text(encoding="utf-8")


def build_tools(n=138):
    return [
        {
            "type": "function",
            "function": {
                "name": f"caldera_mcp_tool_{i}",
                "description": f"Execute structured repository inspection, deployment orchestration, and diagnostics for subsystem #{i}. Returns canonical JSON status with pagination cursor, latency metrics, and schema version.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "workspace_id": {"type": "string", "description": "Target workspace identifier (UUID or slug)"},
                        "path": {"type": "string", "description": "Relative POSIX file or directory path within the repository"},
                        "filter": {"type": "string", "description": "Optional regex or glob filter expression"},
                        "include_metadata": {"type": "boolean", "description": "Include timestamps, SHA-256 digests, and owner annotations"},
                        "max_results": {"type": "integer", "description": "Upper bound on returned records per page (1..1000)"},
                    },
                    "required": ["workspace_id", "path"],
                },
            },
        }
        for i in range(n)
    ]


def build_text(target_bytes: int, seed: int) -> str:
    chunk = (
        f"Section {seed}: Distributed inference latency depends on HTTP parsing, JSON decoding, "
        "chat template rendering, BPE tokenization, and lock-free token streaming across concurrent workers.\n"
    )
    reps = max(1, target_bytes // len(chunk) + 1)
    return (chunk * reps)[:target_bytes]


def main():
    tpl = Inkling2().template(OFFICIAL)
    tools = build_tools(138)
    sys_57k = build_text(145_000, 1)
    payload_57k = json.dumps(
        {
            "model": "Inkling-2-Mini",
            "stream": True,
            "max_tokens": 16,
            "tools": tools,
            "messages": [
                {"role": "system", "content": sys_57k},
                {"role": "user", "content": "Summarize the subsystem architecture."},
            ],
        }
    ).encode("utf-8")

    # 1. Python single-request host prep (JSON + openai_to_messages + Jinja2 render ONLY — NO BPE, NO HTTP!)
    times_cold = []
    for _ in range(5):
        t0 = time.perf_counter()
        body = json.loads(payload_57k)
        msgs, tlist, kwargs = openai_to_messages(body)
        _ = tpl.render(msgs, tools=tlist, **kwargs)
        times_cold.append((time.perf_counter() - t0) * 1000.0)
    print(f"[Python v19 host prep ONLY (no BPE/HTTP)] 57.5K single: p50 = {statistics.median(times_cold):.2f} ms (runs: {[round(x, 1) for x in times_cold]})")

    # 2. Python 64-way concurrent burst under GIL (JSON + openai_to_messages + Jinja2 render ONLY — NO BPE, NO HTTP!)
    req_bodies = [
        json.dumps(
            {
                "model": "Inkling-2-Mini",
                "stream": True,
                "max_tokens": 16,
                "tools": tools,
                "messages": [
                    {"role": "system", "content": sys_57k},
                    {"role": "user", "content": f"User #{i}: summarize module {i}."},
                ],
            }
        ).encode("utf-8")
        for i in range(64)
    ]
    barrier = threading.Barrier(64)
    lat = [0.0] * 64

    def worker(idx):
        barrier.wait()
        t0 = time.perf_counter()
        body = json.loads(req_bodies[idx])
        msgs, tlist, kwargs = openai_to_messages(body)
        _ = tpl.render(msgs, tools=tlist, **kwargs)
        lat[idx] = (time.perf_counter() - t0) * 1000.0

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(64)]
    tw0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = (time.perf_counter() - tw0) * 1000.0
    lat.sort()
    p50 = lat[32]
    p95 = lat[int(63 * 0.95)]
    print(f"[Python v19 host prep ONLY (no BPE/HTTP)] 57.5K N=64 burst: p50 = {p50:.2f} ms | p95 = {p95:.2f} ms | wall = {wall:.1f} ms")


if __name__ == "__main__":
    main()
