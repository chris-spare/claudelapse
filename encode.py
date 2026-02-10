#!/usr/bin/env python3
"""Encode a new video from sections, speeding up speech and silence differently.

Speech sections: sped up to 1.3x (audio pitch-corrected via atempo).
Silence sections: compressed to 2 seconds each, audio replaced with quiet pink
noise, video desaturated 50%.

Uses a single ffmpeg filter_complex to trim, filter, and concat in one pass.

Usage:
    python encode.py --input sections.json --output output.mp4
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def build_filter_complex(sections: list[dict]) -> str:
    """Build a single filter_complex string that processes all sections."""
    filters = []
    v_outputs = []
    a_outputs = []

    for i, section in enumerate(sections):
        start_s = section["start_ms"] / 1000
        end_s = section["end_ms"] / 1000

        if section["type"] == "speech":
            # Trim video, speed up 1.3x, reset timestamps
            filters.append(
                f"[0:v]trim=start={start_s}:end={end_s},setpts=PTS-STARTPTS,"
                f"setpts=PTS/{1.3}[v{i}]"
            )
            # Trim audio, speed up 1.3x
            filters.append(
                f"[0:a]atrim=start={start_s}:end={end_s},asetpts=PTS-STARTPTS,"
                f"atempo={1.3}[a{i}]"
            )
        else:
            # Silence: trim video, speed up to fit 2s, desaturate
            duration_s = end_s - start_s
            speed_factor = duration_s / 2.0
            filters.append(
                f"[0:v]trim=start={start_s}:end={end_s},setpts=PTS-STARTPTS,"
                f"setpts=PTS/{speed_factor},eq=saturation=0.5[v{i}]"
            )
            # Generate pink noise for 2 seconds
            filters.append(
                f"anoisesrc=color=pink:amplitude=0.003:duration=2.0:sample_rate=48000[a{i}]"
            )

        v_outputs.append(f"[v{i}]")
        a_outputs.append(f"[a{i}]")

    n = len(sections)
    concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(n))
    filters.append(f"{concat_inputs}concat=n={n}:v=1:a=1[vout][aout]")

    return ";".join(filters)


def main():
    parser = argparse.ArgumentParser(
        description="Encode video with speech sped up and silence compressed."
    )
    parser.add_argument("--input", required=True, help="Path to sections JSON from cut.py")
    parser.add_argument("--output", required=True, help="Path to output video file")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    data = json.loads(input_path.read_text())
    source = data["source"]
    sections = data["sections"]

    if not Path(source).exists():
        print(f"Error: source video not found: {source}", file=sys.stderr)
        sys.exit(1)

    print(f"Source: {source}", file=sys.stderr)
    print(f"Sections: {len(sections)}", file=sys.stderr)
    for i, s in enumerate(sections):
        dur = (s["end_ms"] - s["start_ms"]) / 1000
        if s["type"] == "speech":
            print(f"  [{i+1}/{len(sections)}] speech {s['start_ms']}ms-{s['end_ms']}ms ({dur:.1f}s -> {dur/1.3:.1f}s)", file=sys.stderr)
        else:
            print(f"  [{i+1}/{len(sections)}] silence {s['start_ms']}ms-{s['end_ms']}ms ({dur:.1f}s -> 2.0s)", file=sys.stderr)

    filter_complex = build_filter_complex(sections)

    cmd = [
        "ffmpeg",
        "-i", source,
        "-filter_complex", filter_complex,
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        "-y", args.output,
    ]

    print("Encoding...", file=sys.stderr)
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg error:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", args.output],
        capture_output=True, text=True,
    )
    final_duration = float(probe.stdout.strip())
    print(f"Done: {args.output} ({final_duration:.1f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()
