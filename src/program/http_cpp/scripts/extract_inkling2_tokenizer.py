import os
#!/usr/bin/env python3
"""Read-only converter: HuggingFace Inkling-2 tokenizer.json -> Basalt tokenizer/ tables.

Writes vocab.json, merges.txt, token_type.json, tokenizer.json into the output directory
so basalt::program::Tokenizer (and caldera-http-cpp) can load the real 200K Inkling-2 BPE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(src: Path, out_dir: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    model = data["model"]
    vocab: dict[str, int] = dict(model["vocab"])
    added = data.get("added_tokens") or []

    max_id = max(vocab.values()) if vocab else -1
    for tok in added:
        tid = int(tok["id"])
        vocab[tok["content"]] = tid
        if tid > max_id:
            max_id = tid

    # GGUF/Basalt token types: 1 = normal, 3 = control (special=True), 4 = user_defined (special=False)
    token_types = [1] * (max_id + 1)
    special_ids: dict[str, int] = {}
    for tok in added:
        tid = int(tok["id"])
        token_types[tid] = 3 if tok.get("special", True) else 4
        special_ids[tok["content"]] = tid

    merges_raw = model.get("merges") or []
    merges_lines: list[str] = []
    for entry in merges_raw:
        if isinstance(entry, list):
            merges_lines.append(f"{entry[0]} {entry[1]}")
        else:
            merges_lines.append(str(entry))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (out_dir / "merges.txt").write_text("\n".join(merges_lines), encoding="utf-8", newline="\n")
    (out_dir / "token_type.json").write_text(json.dumps(token_types), encoding="utf-8")
    cfg = {
        "model": "gpt2",
        "pre": "inkling2",
        "ignore_merges": bool(model.get("ignore_merges", True)),
        "vocab_size": max_id + 1,
        "n_merges": len(merges_lines),
        "special_ids": special_ids,
        "add_bos_token": False,
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {out_dir}: vocab={max_id + 1}, merges={len(merges_lines)}, added={len(added)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        type=Path,
        default=Path(os.environ.get("INKLING_TOKENIZER_JSON", "tokenizer.json")),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "testdata" / "inkling2_tokenizer",
    )
    args = ap.parse_args()
    convert(args.src, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
