#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vtt_to_jsonl.py

Parse a VTT-like transcript file shaped as:

<cue_id>
<HH:MM:SS.mmm --> HH:MM:SS.mmm>
<text line 1>
<text line 2>
(blank line)

and convert it to JSONL with fields:
- id (str)
- start (float seconds)
- end (float seconds)
- text (str, lines joined with '\n')
- type ("final")

Usage:
  python vtt_to_jsonl.py input.vtt output.jsonl

Notes:
- Skips "WEBVTT" header and NOTE/STYLE/REGION blocks if present.
- Tolerates extra spaces and optional cue settings after timestamps (e.g. "align:start").
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional, Tuple, List


TS_LINE_RE = re.compile(
    r"^\s*(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}\.\d{3})(?:\s+.*)?\s*$"
)


def ts_to_seconds(ts: str) -> float:
    # "HH:MM:SS.mmm"
    hh, mm, ss_mmm = ts.split(":")
    ss, mmm = ss_mmm.split(".")
    return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(mmm) / 1000.0


def parse_vtt_like(text: str) -> List[dict]:
    lines = text.splitlines()
    i = 0
    n = len(lines)
    out: List[dict] = []

    def skip_block(start_idx: int) -> int:
        """Skip until blank line (VTT NOTE/STYLE/REGION blocks)."""
        j = start_idx
        while j < n and lines[j].strip() != "":
            j += 1
        while j < n and lines[j].strip() == "":
            j += 1
        return j

    # Skip BOM/WEBVTT header if present
    while i < n and lines[i].strip() == "":
        i += 1
    if i < n and lines[i].strip().upper().startswith("WEBVTT"):
        i += 1
        # Skip header metadata lines until blank line
        while i < n and lines[i].strip() != "":
            i += 1
        while i < n and lines[i].strip() == "":
            i += 1

    while i < n:
        # Skip blank lines
        if lines[i].strip() == "":
            i += 1
            continue

        # Skip NOTE/STYLE/REGION blocks if present
        head = lines[i].strip()
        if head.startswith("NOTE") or head.startswith("STYLE") or head.startswith("REGION"):
            i = skip_block(i)
            continue

        cue_id = lines[i].strip()
        i += 1

        # If the cue_id line is actually a timestamp line, treat id as None
        m = TS_LINE_RE.match(cue_id)
        if m:
            cue_id = ""
            ts_line = m
        else:
            # Expect timestamp line next
            if i >= n:
                break
            ts_line_raw = lines[i].strip()
            ts_line = TS_LINE_RE.match(ts_line_raw)
            if not ts_line:
                # Not a valid cue; skip until next blank line
                i = skip_block(i)
                continue
            i += 1

        start_ts, end_ts = ts_line.group(1), ts_line.group(2)
        start_sec = ts_to_seconds(start_ts)
        end_sec = ts_to_seconds(end_ts)

        # Collect text lines until blank line
        text_lines: List[str] = []
        while i < n and lines[i].strip() != "":
            text_lines.append(lines[i].rstrip("\n"))
            i += 1

        # Consume following blank lines
        while i < n and lines[i].strip() == "":
            i += 1

        cue_text = "\n".join(text_lines).strip()
        if cue_text == "" and cue_id == "":
            continue

        out.append(
            {
                "id": cue_id,
                "start": start_sec,
                "end": end_sec,
                "text": cue_text,
                "type": "final",
            }
        )

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="Input .vtt (or vtt-like) text file")
    ap.add_argument("output", type=Path, help="Output .jsonl file")
    ap.add_argument("--ensure-ascii", action="store_true", help="Escape non-ASCII in JSON output")
    args = ap.parse_args()

    raw = args.input.read_text(encoding="utf-8")
    records = parse_vtt_like(raw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        for idx, rec in enumerate(records, 1):
            if not isinstance(rec, dict):
                raise TypeError(f"Record #{idx} is not a dict: {type(rec)}")
            line = json.dumps(
                rec,
                ensure_ascii=args.ensure_ascii,
                separators=(",", ":"),   # force single-line compact JSON
            )
            f.write(line + "\n")

    print(f"Wrote {len(records)} records to {args.output}")



if __name__ == "__main__":
    main()
