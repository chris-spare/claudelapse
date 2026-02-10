#!/usr/bin/env python3
"""Video speech extraction & transcription pipeline.

Extracts audio from a video file, detects speech segments using silero-vad,
and transcribes each segment using mlx-whisper. All processing runs locally.

Usage:
    python analyze.py --input video.mp4 --output analysis.json
    python analyze.py --input video.mp4 --output analysis.json --threshold 0.5 --min-speech 250 --min-silence 100
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16000


def extract_audio(video_path: str, wav_path: str) -> None:
    """Extract 16kHz mono WAV audio from video using ffmpeg."""
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vn",                    # no video
        "-acodec", "pcm_s16le",   # 16-bit PCM
        "-ar", str(SAMPLE_RATE),  # 16kHz
        "-ac", "1",               # mono
        "-y",                     # overwrite
        wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffmpeg error:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)


def load_wav_as_tensor(wav_path: str) -> torch.Tensor:
    """Load a 16kHz mono WAV file as a float32 torch tensor."""
    import wave
    with wave.open(wav_path, "rb") as wf:
        assert wf.getnchannels() == 1, "Expected mono audio"
        assert wf.getsampwidth() == 2, "Expected 16-bit audio"
        assert wf.getframerate() == SAMPLE_RATE, f"Expected {SAMPLE_RATE}Hz audio"
        frames = wf.readframes(wf.getnframes())
    audio_np = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return torch.from_numpy(audio_np)


def detect_speech(
    audio: torch.Tensor,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    min_silence_duration_ms: int = 100,
) -> list[dict]:
    """Run silero-vad on audio tensor, return speech segments."""
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        trust_repo=True,
    )
    get_speech_timestamps = utils[0]

    segments = get_speech_timestamps(
        audio,
        model,
        sampling_rate=SAMPLE_RATE,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        return_seconds=True,
    )
    return segments


def transcribe_segments(
    audio: torch.Tensor,
    segments: list[dict],
) -> list[dict]:
    """Transcribe each speech segment using mlx-whisper."""
    import mlx_whisper

    results = []
    for seg in segments:
        start_s = seg["start"]
        end_s = seg["end"]
        start_sample = int(start_s * SAMPLE_RATE)
        end_sample = int(end_s * SAMPLE_RATE)
        chunk = audio[start_sample:end_sample].numpy()

        out = mlx_whisper.transcribe(
            chunk,
            path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
        )
        text = out["text"].strip()

        results.append({
            "start_ms": round(start_s * 1000),
            "end_ms": round(end_s * 1000),
            "text": text,
        })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Extract and transcribe speech from video files."
    )
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="VAD speech probability threshold (default: 0.5)")
    parser.add_argument("--min-speech", type=int, default=250,
                        help="Min speech duration in ms (default: 250)")
    parser.add_argument("--min-silence", type=int, default=100,
                        help="Min silence duration in ms (default: 100)")
    args = parser.parse_args()

    video_path = Path(args.input)
    if not video_path.exists():
        print(f"Error: file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = str(Path(tmpdir) / "audio.wav")

        print("Extracting audio...", file=sys.stderr)
        extract_audio(str(video_path), wav_path)

        print("Loading audio...", file=sys.stderr)
        audio = load_wav_as_tensor(wav_path)
        duration_s = len(audio) / SAMPLE_RATE
        print(f"Audio duration: {duration_s:.1f}s", file=sys.stderr)

    print("Detecting speech segments...", file=sys.stderr)
    segments = detect_speech(
        audio,
        threshold=args.threshold,
        min_speech_duration_ms=args.min_speech,
        min_silence_duration_ms=args.min_silence,
    )
    print(f"Found {len(segments)} speech segment(s)", file=sys.stderr)

    if not segments:
        output = {"source": str(video_path), "duration_ms": round(duration_s * 1000), "segments": []}
        output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
        print(f"Wrote {output_path}", file=sys.stderr)
        return

    print("Transcribing...", file=sys.stderr)
    results = transcribe_segments(audio, segments)

    output = {
        "source": str(video_path),
        "duration_ms": round(duration_s * 1000),
        "segments": results,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"Wrote {output_path} ({len(results)} segments)", file=sys.stderr)


if __name__ == "__main__":
    main()
