# Hand Pixelator

Hold up both hands. Your thumbs and index fingers are the four corners of a
shape, and everything inside it gets an effect. Pinch to close the shape, open
your fingers to make it taller, and move your hands apart to make it wider.

**Shatter:** pinch both hands shut, then snap them open. The shape explodes into
blocks and the next effect appears.

## Run

Double-click `Start.command`, or from this folder:

    .venv/bin/python app.py

macOS will ask for camera access for your terminal the first time.

## Keys

| Key | Action |
|---|---|
| `1` | Minecraft blocks |
| `2` | Red pixels (starts here) |
| `3` | Translucent pixels |
| `4` | Thermal camera |
| `5` | Glitch |
| `space` | Next effect |
| `v` | Next motion: shockwave, rain, swarm, still (effects 1-3) |
| `+` / `-` | Bigger / smaller blocks (effects 1-3) |
| `[` / `]` | Translucent: more see-through / more solid |
| `m` | Minecraft: block colors on/off |
| `r` | Start / stop recording; clips go in `clips/` (no sound) |
| `q` | Quit |

## Files

- `app.py` - camera loop, shape, effects and keys
- `shatter.py` - snap gesture and flying blocks (gesture tuning at the top)
- `recorder.py` - saves clips
- `hand_landmarker.task` - MediaPipe hand model (downloaded from Google)

## Setup (already done on this machine)

    uv venv --python 3.14 .venv
    uv pip install --python .venv/bin/python -r requirements.txt

Use the `.venv` Python: MediaPipe 1.0.1 crashes while loading the hand model
(`Check failed: service_ Service is unavailable`). 1.2.3 works.
