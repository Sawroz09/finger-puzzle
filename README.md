# Finger-Controlled Camera Sliding Puzzle

Your webcam takes a photo, slices it into a sliding tile puzzle, and you
solve it just by **pointing your finger at the screen** — no mouse, no
touchscreen, no keyboard while playing.

## Setup

1. Install Python 3.9–3.12 (MediaPipe wheels track recent Python versions —
   if `pip install mediapipe` fails on your version, the error message will
   say which Python versions are supported; switching to one of those fixes it).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Run it:
   ```
   python finger_puzzle.py
   ```

On first run the app automatically downloads a small hand-tracking model
file (`hand_landmarker.task`, a few MB) from Google into the same folder.
This needs an internet connection once — after that it works fully offline.

## How to play

1. A live camera preview opens. Aim it at whatever you want as the puzzle
   picture (your face, a toy, a drawing — anything), then press **SPACE**.
2. The photo is sliced into a grid with one empty slot.
3. **Point with your index finger** (no need to touch anything):
   - Hover over a tile **next to the empty slot** and hold still for a
     moment → it gets picked up (yellow highlight).
   - Hover over the **empty slot** → the tile slides into it.
   - Hover the same tile again → cancels the pick-up.
4. Reassemble the photo. The moment it's solved, the camera automatically
   takes a **new photo** and a fresh puzzle starts — no input needed.

### Keyboard (setup only, not needed while playing)
| Key | Action |
|-----|--------|
| `SPACE` | Capture a new photo right now |
| `r` | Reshuffle the current photo |
| `3` / `4` / `5` | Set grid size (3x3, 4x4, 5x5) — applies next capture |
| `q` / `Esc` | Quit |

## Tuning

Open `finger_puzzle.py` and adjust the constants near the top:
- `CAM_INDEX` — change if you have more than one camera
- `DWELL_TIME` — how long (seconds) you must hover to "click" a tile
- `CANVAS_SIZE` — puzzle window resolution

## Troubleshooting

- **Camera won't open**: try `CAM_INDEX = 1` (or 2) if you have multiple
  cameras, or check no other app is using the webcam.
- **Finger not detected**: make sure your hand is well lit and fully
  visible in frame; the dwell-progress ring only appears once a hand is found.
- **Model download fails**: download the URL printed in the error message
  manually and save it as `hand_landmarker.task` next to the script.
