# claudelapse

Speed up silence in screen recordings. Speech sections play at 1.3x; silence sections compress to 2 seconds each (desaturated, with pink noise).

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires ffmpeg.

## Usage

```bash
python analyze.py --input recording.mov --output analysis.json
python cut.py --input analysis.json --output sections.json
python encode.py --input sections.json --output output.mp4
```
