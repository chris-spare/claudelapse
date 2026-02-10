#!/usr/bin/env python3
"""Merge analyzed speech segments into speech/silence sections for video editing.

Reads the JSON output from analyze.py, filters empty transcriptions, merges
segments with small gaps, and outputs alternating speech/silence sections.

Usage:
    python cut.py --input analysis.json --output sections.json
    python cut.py --input analysis.json --output sections.json --max-gap 4000
"""

import argparse
import json
import sys
from pathlib import Path


def filter_empty(segments: list[dict]) -> list[dict]:
    """Remove segments with empty or whitespace-only transcriptions."""
    filtered = [s for s in segments if s["text"].strip()]
    removed = len(segments) - len(filtered)
    if removed:
        print(f"Filtered out {removed} empty transcription(s)", file=sys.stderr)
    return filtered


def merge_segments(segments: list[dict], max_gap_ms: int) -> list[dict]:
    """Merge consecutive segments separated by gaps <= max_gap_ms."""
    if not segments:
        return []

    merged = [dict(segments[0])]
    for seg in segments[1:]:
        gap = seg["start_ms"] - merged[-1]["end_ms"]
        if gap <= max_gap_ms:
            merged[-1]["end_ms"] = seg["end_ms"]
            merged[-1]["text"] += " " + seg["text"]
        else:
            merged.append(dict(seg))

    print(f"Merged {len(segments)} segments into {len(merged)} section(s)", file=sys.stderr)
    return merged


def build_sections(segments: list[dict], duration_ms: int) -> list[dict]:
    """Build alternating speech/silence sections covering the full video."""
    # Extend first segment to start and last to end
    segments[0]["start_ms"] = 0
    segments[-1]["end_ms"] = duration_ms

    sections = []
    for i, seg in enumerate(segments):
        sections.append({
            "type": "speech",
            "start_ms": seg["start_ms"],
            "end_ms": seg["end_ms"],
            "text": seg["text"],
        })
        # Add silence gap between this and next segment
        if i < len(segments) - 1:
            next_seg = segments[i + 1]
            if seg["end_ms"] < next_seg["start_ms"]:
                sections.append({
                    "type": "silence",
                    "start_ms": seg["end_ms"],
                    "end_ms": next_seg["start_ms"],
                })

    return sections


def add_speech_buffer(sections: list[dict], buffer_ms: int, duration_ms: int) -> list[dict]:
    """Expand each speech section by buffer_ms on both sides, shrinking adjacent silence."""
    for i, sec in enumerate(sections):
        if sec["type"] != "speech":
            continue
        # Expand start earlier (into previous silence)
        new_start = max(0, sec["start_ms"] - buffer_ms)
        if i > 0 and sections[i - 1]["type"] == "silence":
            new_start = max(sections[i - 1]["start_ms"], new_start)
            sections[i - 1]["end_ms"] = new_start
        sec["start_ms"] = new_start

        # Expand end later (into next silence)
        new_end = min(duration_ms, sec["end_ms"] + buffer_ms)
        if i < len(sections) - 1 and sections[i + 1]["type"] == "silence":
            new_end = min(sections[i + 1]["end_ms"], new_end)
            sections[i + 1]["start_ms"] = new_end
        sec["end_ms"] = new_end

    # Remove any silence sections that got fully consumed
    sections = [s for s in sections if s["end_ms"] > s["start_ms"]]
    return sections


def main():
    parser = argparse.ArgumentParser(
        description="Merge speech segments into sections for video editing."
    )
    parser.add_argument("--input", required=True, help="Path to analysis JSON from analyze.py")
    parser.add_argument("--output", required=True, help="Path to output sections JSON")
    parser.add_argument("--max-gap", type=int, default=4000,
                        help="Max silence gap in ms to merge across (default: 4000)")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(input_path.read_text())
    source = data["source"]
    duration_ms = data["duration_ms"]
    segments = data["segments"]
    print(f"Loaded {len(segments)} segments, duration {duration_ms}ms ({duration_ms/1000:.1f}s)", file=sys.stderr)

    segments = filter_empty(segments)
    if not segments:
        print("No speech segments remain after filtering.", file=sys.stderr)
        output_path = Path(args.output)
        output_path.write_text(json.dumps({"source": source, "sections": []}, indent=2))
        return

    segments = merge_segments(segments, args.max_gap)
    sections = build_sections(segments, duration_ms)
    sections = add_speech_buffer(sections, buffer_ms=500, duration_ms=duration_ms)

    speech_sections = [s for s in sections if s["type"] == "speech"]
    silence_sections = [s for s in sections if s["type"] == "silence"]
    speech_ms = sum(s["end_ms"] - s["start_ms"] for s in speech_sections)
    silence_ms = sum(s["end_ms"] - s["start_ms"] for s in silence_sections)

    print(f"Result: {len(speech_sections)} speech, {len(silence_sections)} silence sections", file=sys.stderr)
    print(f"Speech: {speech_ms/1000:.1f}s, Silence: {silence_ms/1000:.1f}s", file=sys.stderr)

    output = {
        "source": source,
        "sections": sections,
    }
    output_path = Path(args.output)
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"Wrote {output_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
