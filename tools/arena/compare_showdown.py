#!/usr/bin/env python3
"""Compile caldera_arena_driver JSON receipts into side-by-side Markdown + JSON scoreboards.

Reads <results-dir>/<engine>/<track>.json (ignoring helper files prefixed with `_`),
enforces anti-gaming validity checks (0 errors, 0 cold-cache violations), computes
speedups relative to a baseline engine, estimates $/1M output tokens at 100% peak and
65% production utilization, and emits both `scoreboard.md` and `scoreboard.json`.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_results(results_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Return mapping: track -> engine -> parsed JSON report."""
    by_track: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for engine_dir in sorted(results_dir.iterdir()):
        if not engine_dir.is_dir():
            continue
        engine = engine_dir.name
        for json_file in sorted(engine_dir.glob("*.json")):
            if json_file.name.startswith("_") or json_file.name == "scoreboard.json":
                continue
            track = json_file.stem
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[compare_showdown] WARNING: skipping invalid JSON {json_file}: {exc}")
                continue
            by_track[track][engine] = data
    return dict(by_track)


def cost_per_m_tokens(agg_tok_s: float, gpu_hourly_usd: float, util: float = 1.0) -> float | None:
    if agg_tok_s <= 0.0 or gpu_hourly_usd <= 0.0 or util <= 0.0:
        return None
    return (gpu_hourly_usd * 1_000_000.0) / (agg_tok_s * 3600.0 * util)


def fmt_cost(val: float | None) -> str:
    return f"${val:.4f}" if val is not None else "N/A"


def fmt_num(val: float, digits: int = 1) -> str:
    return f"{val:.{digits}f}"


def status_badge(rec: dict[str, Any]) -> str:
    errs = int(rec.get("error_requests", 0))
    cold_v = int(rec.get("cold_cache_violations", 0))
    ok = int(rec.get("ok_requests", 0))
    if ok == 0 or errs > 0:
        return f"FAIL ({errs} err)"
    if cold_v > 0:
        return f"DISQUALIFIED ({cold_v} cache-hit)"
    return "PASS"


def strip_pass_suffix(engine: str) -> str:
    return re.sub(r"_pass\d+$", "", engine)


def pick_baseline(engines: list[str], preferred: str | None) -> str | None:
    if preferred:
        if preferred in engines:
            return preferred
        pref_base = strip_pass_suffix(preferred)
        for eng in engines:
            if strip_pass_suffix(eng) == pref_base:
                return eng
    for cand in ("caldera-stock", "vllm", "sglang", "llamacpp"):
        if cand in engines:
            return cand
        for eng in engines:
            if strip_pass_suffix(eng) == cand:
                return eng
    return engines[0] if engines else None


def build_scoreboard(
    by_track: dict[str, dict[str, dict[str, Any]]],
    gpu_hourly_usd: float,
    baseline_pref: str | None,
) -> tuple[str, dict[str, Any]]:
    md_lines: list[str] = [
        "# Caldera Neutral Arena Showdown Scoreboard",
        "",
        f"- **GPU Cost Reference:** `${gpu_hourly_usd:.2f}/GPU-hr` (100% peak / 65% prod utilization)",
        "- **Clocking:** Strict external client-clock TCP SSE (`caldera_arena_driver`)",
        "",
    ]

    summary_json: dict[str, Any] = {
        "gpu_hourly_usd": gpu_hourly_usd,
        "tracks": {},
    }

    for track in sorted(by_track.keys()):
        entries = by_track[track]
        engines = sorted(entries.keys())
        base_eng = pick_baseline(engines, baseline_pref)
        base_rec = entries.get(base_eng) if base_eng else None

        md_lines.append(f"## Track: `{track}`")
        md_lines.append("")
        md_lines.append(
            "| Engine | Status | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 / max (ms) | "
            "Steady Agg (tok/s) | Per-User p50 (tok/s) | UTF-8 (KB/s) | $/1M Out (100% / 65%) | Speedup vs Base |"
        )
        md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")

        track_rows: list[dict[str, Any]] = []
        has_mixed_qos = any(bool(e.get("mixed_qos", {}).get("enabled")) for e in entries.values())

        for eng in engines:
            rec = entries[eng]
            ttft = rec.get("ttft", {})
            itl = rec.get("itl", {})
            pu = rec.get("per_user_tok_s", {})
            steady = float(rec.get("steady_agg_tok_s", 0.0))
            utf8_kbs = float(rec.get("utf8_kb_s", 0.0))
            c100 = cost_per_m_tokens(steady, gpu_hourly_usd, 1.0)
            c65 = cost_per_m_tokens(steady, gpu_hourly_usd, 0.65)
            badge = status_badge(rec)

            speedup_str = "1.00x"
            speedup_val: float | None = 1.0
            if base_rec is not None and eng != base_eng:
                if rec.get("mode") == "cold":
                    b_ttft = float(base_rec.get("ttft", {}).get("p50_ms", 0.0))
                    e_ttft = float(ttft.get("p50_ms", 0.0))
                    if b_ttft > 0.0 and e_ttft > 0.0:
                        speedup_val = b_ttft / e_ttft
                        speedup_str = f"{speedup_val:.2f}x (TTFT)"
                    else:
                        speedup_val = None
                        speedup_str = "N/A"
                else:
                    b_agg = float(base_rec.get("steady_agg_tok_s", 0.0))
                    if b_agg > 0.0 and steady > 0.0:
                        speedup_val = steady / b_agg
                        speedup_str = f"{speedup_val:.2f}x"
                    else:
                        speedup_val = None
                        speedup_str = "N/A"

            ttft_s = f"{fmt_num(ttft.get('p50_ms', 0.0))} / {fmt_num(ttft.get('p95_ms', 0.0))} / {fmt_num(ttft.get('p99_ms', 0.0))}"
            itl_s = (
                f"{fmt_num(itl.get('p50_ms', 0.0))} / {fmt_num(itl.get('p95_ms', 0.0))} / "
                f"{fmt_num(itl.get('p99_ms', 0.0))} / {fmt_num(itl.get('max_ms', 0.0))}"
            )
            cost_s = f"{fmt_cost(c100)} / {fmt_cost(c65)}"
            md_lines.append(
                f"| `{eng}` | {badge} | {ttft_s} | {itl_s} | "
                f"{fmt_num(steady)} | {fmt_num(pu.get('p50', 0.0))} | {fmt_num(utf8_kbs)} | {cost_s} | {speedup_str} |"
            )

            track_rows.append(
                {
                    "engine": eng,
                    "status": badge,
                    "ok_requests": rec.get("ok_requests", 0),
                    "error_requests": rec.get("error_requests", 0),
                    "cold_cache_violations": rec.get("cold_cache_violations", 0),
                    "ttft": ttft,
                    "itl": itl,
                    "steady_agg_tok_s": steady,
                    "e2e_agg_tok_s": rec.get("e2e_agg_tok_s", 0.0),
                    "per_user_p50_tok_s": pu.get("p50", 0.0),
                    "utf8_kb_s": utf8_kbs,
                    "finish_reasons": rec.get("finish_reasons", {}),
                    "usd_per_1m_out_100pct": c100,
                    "usd_per_1m_out_65pct": c65,
                    "speedup_vs_baseline": speedup_val,
                    "mixed_qos": rec.get("mixed_qos", {}),
                }
            )

        md_lines.append("")

        if has_mixed_qos:
            md_lines.append(f"### Mixed-Load QoS Stutter Breakdown (`{track}`)")
            md_lines.append("")
            md_lines.append(
                "| Engine | BG Cold TTFT (ms) | FG ITL BEFORE p50/p99/max (ms) | "
                "FG ITL DURING p50/p99/max (ms) | FG ITL AFTER p50/p99/max (ms) | Min FG Events/s |"
            )
            md_lines.append("|---|---:|---:|---:|---:|---:|")
            for eng in engines:
                mq = entries[eng].get("mixed_qos", {})
                if not mq.get("enabled"):
                    continue
                b = mq.get("fg_itl_before", {})
                d = mq.get("fg_itl_during", {})
                a = mq.get("fg_itl_after", {})
                md_lines.append(
                    f"| `{eng}` | {fmt_num(mq.get('bg_ttft_ms', 0.0))} | "
                    f"{fmt_num(b.get('p50_ms', 0.0))} / {fmt_num(b.get('p99_ms', 0.0))} / {fmt_num(b.get('max_ms', 0.0))} | "
                    f"{fmt_num(d.get('p50_ms', 0.0))} / {fmt_num(d.get('p99_ms', 0.0))} / {fmt_num(d.get('max_ms', 0.0))} | "
                    f"{fmt_num(a.get('p50_ms', 0.0))} / {fmt_num(a.get('p99_ms', 0.0))} / {fmt_num(a.get('max_ms', 0.0))} | "
                    f"{mq.get('min_events_per_sec_during_bg', 0)} |"
                )
            md_lines.append("")

        summary_json["tracks"][track] = {
            "baseline_engine": base_eng,
            "engines": track_rows,
        }

    return "\n".join(md_lines) + "\n", summary_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile Caldera Arena showdown results into Markdown + JSON.")
    parser.add_argument("--results-dir", required=True, help="Directory containing <engine>/<track>.json files")
    parser.add_argument("--baseline", default=None, help="Baseline engine name for speedup column")
    parser.add_argument("--gpu-hourly-usd", type=float, default=1.63, help="GPU hourly rate in USD (default: 1.63)")
    parser.add_argument("--out-md", default=None, help="Output Markdown scoreboard path")
    parser.add_argument("--out-json", default=None, help="Output combined JSON scoreboard path")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        raise SystemExit(f"Error: results directory not found: {results_dir}")

    by_track = load_results(results_dir)
    if not by_track:
        raise SystemExit(f"Error: no <engine>/<track>.json files found under {results_dir}")

    md_text, json_obj = build_scoreboard(by_track, args.gpu_hourly_usd, args.baseline)

    if args.out_md:
        Path(args.out_md).write_text(md_text, encoding="utf-8")
    else:
        print(md_text)

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(json_obj, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
