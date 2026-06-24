"""
Finger-Controlled Camera Sliding Puzzle
----------------------------------------
Takes a snapshot from your webcam, slices it into an N x N sliding puzzle,
and lets you solve it by POINTING with your index finger (no touching,
no mouse, no keyboard while playing).

Controls (point-based):
    - Hover your fingertip over a tile that sits NEXT TO the empty slot
      and hold still for a moment -> the tile gets "picked up" (yellow border).
    - Hover over the empty slot -> the picked-up tile slides into it.
    - Hover over the same tile again -> cancels the pick-up.
    - Solve the picture and a brand new puzzle is captured automatically.

Keyboard (only needed for setup, not for playing):
    SPACE  - capture a new photo right now / start
    r      - reshuffle the current photo
    3 4 5  - change grid size (applies to the next capture)
    q/ESC  - quit
"""

import os
import time
import random
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------- config ---
CANVAS_SIZE = 600          # the square puzzle is rendered at this resolution
DWELL_TIME = 0.7           # seconds you must hover to "click" a cell
CAM_INDEX = 0              # change if you have multiple webcams
SOLVED_DISPLAY_TIME = 2.0  # seconds to show the "Solved!" banner

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")


def ensure_model():
    """Download the hand-tracking model the first time the app runs."""
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading hand-tracking model (one-time, a few MB)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")
    except Exception as e:
        raise SystemExit(
            f"Could not download the hand-tracking model automatically ({e}).\n"
            f"Please download it manually from:\n  {MODEL_URL}\n"
            f"and save it as:\n  {MODEL_PATH}"
        )


def create_hand_landmarker():
    ensure_model()
    base_options = mp_tasks.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


# --------------------------------------------------------------- puzzle ----
class SlidingPuzzle:
    """Classic N x N sliding tile puzzle sliced from a square source image."""

    def __init__(self, image_bgr, n):
        self.n = n
        self.tile_size = CANVAS_SIZE // n
        self.tiles = self._slice_image(image_bgr, n)
        self.blank_id = n * n - 1
        self.board = list(range(n * n))  # board[position] = tile_id
        self.moves = 0
        self.shuffle()

    def _slice_image(self, image_bgr, n):
        img = cv2.resize(image_bgr, (CANVAS_SIZE, CANVAS_SIZE))
        ts = self.tile_size
        return [
            img[r * ts:(r + 1) * ts, c * ts:(c + 1) * ts].copy()
            for r in range(n) for c in range(n)
        ]

    def blank_pos(self):
        return self.board.index(self.blank_id)

    def _rc(self, pos):
        return divmod(pos, self.n)

    def _pos(self, r, c):
        return r * self.n + c

    def neighbors(self, pos):
        r, c = self._rc(pos)
        out = []
        if r > 0: out.append(self._pos(r - 1, c))
        if r < self.n - 1: out.append(self._pos(r + 1, c))
        if c > 0: out.append(self._pos(r, c - 1))
        if c < self.n - 1: out.append(self._pos(r, c + 1))
        return out

    def shuffle(self, num_moves=250):
        """Shuffle using only legal slides, so it's always solvable."""
        blank = self.blank_pos()
        last = -1
        for _ in range(num_moves):
            choices = [p for p in self.neighbors(blank) if p != last]
            nxt = random.choice(choices)
            self.board[blank], self.board[nxt] = self.board[nxt], self.board[blank]
            last, blank = blank, nxt
        self.moves = 0

    def is_solved(self):
        return self.board == list(range(self.n * self.n))

    def try_move(self, pos):
        """Slide the tile at `pos` into the blank, if they're adjacent."""
        blank = self.blank_pos()
        if pos in self.neighbors(blank):
            self.board[blank], self.board[pos] = self.board[pos], self.board[blank]
            self.moves += 1
            return True
        return False

    def render(self, selected_pos=None):
        canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
        ts = self.tile_size
        for pos, tile_id in enumerate(self.board):
            r, c = self._rc(pos)
            y0, x0 = r * ts, c * ts
            if tile_id == self.blank_id:
                canvas[y0:y0 + ts, x0:x0 + ts] = (20, 20, 20)
                cv2.putText(canvas, "EMPTY", (x0 + 10, y0 + ts // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1, cv2.LINE_AA)
            else:
                canvas[y0:y0 + ts, x0:x0 + ts] = self.tiles[tile_id]
                cv2.putText(canvas, str(tile_id + 1), (x0 + 6, y0 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y0), (x0 + ts, y0 + ts), (50, 50, 50), 1)
            if selected_pos == pos:
                cv2.rectangle(canvas, (x0 + 3, y0 + 3), (x0 + ts - 3, y0 + ts - 3),
                              (0, 255, 255), 4)
        return canvas


# ------------------------------------------------------------------ util ---
def center_square(frame):
    """Crop a frame to a centered square."""
    h, w = frame.shape[:2]
    s = min(h, w)
    y0 = (h - s) // 2
    x0 = (w - s) // 2
    return frame[y0:y0 + s, x0:x0 + s]


def draw_text_bar(canvas, lines):
    overlay = canvas.copy()
    bar_h = 24 * len(lines) + 14
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], bar_h), (0, 0, 0), -1)
    canvas[:] = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (10, 24 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def draw_cursor(canvas, x, y, progress):
    cv2.circle(canvas, (x, y), 14, (0, 165, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 4, (0, 165, 255), -1, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(canvas, (x, y), (20, 20), -90, 0, 360 * min(progress, 1.0),
                    (0, 255, 0), 3, cv2.LINE_AA)


# ------------------------------------------------------------------ main ---
def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print(f"Could not open camera index {CAM_INDEX}. "
              f"Try changing CAM_INDEX at the top of the script.")
        return

    n = 3                      # default grid size (3x3); change with 3/4/5 keys
    puzzle = None
    state = "CAPTURE"          # "CAPTURE" -> waiting for first photo, "PLAY" -> solving
    selected_pos = None
    hover_cell = None
    hover_start = None
    solved_at = None

    print("Window opened. Press SPACE to capture your first puzzle photo.")

    with create_hand_landmarker() as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)          # mirror for natural pointing
            frame_sq = center_square(frame)     # square crop, used for both photo + tracking

            # ---- hand tracking on the square crop -------------------------
            rgb = cv2.cvtColor(frame_sq, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            result = landmarker.detect(mp_image)
            fingertip = None
            if result.hand_landmarks:
                lm = result.hand_landmarks[0][8]  # index fingertip
                fingertip = (lm.x, lm.y)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key in (ord('3'), ord('4'), ord('5')):
                n = int(chr(key))
                print(f"Grid size set to {n}x{n} (applies on next capture).")
            elif key == ord('r') and puzzle is not None:
                puzzle.shuffle()
                selected_pos, hover_cell, hover_start, solved_at = None, None, None, None
            elif key == ord(' '):
                puzzle = SlidingPuzzle(frame_sq, n)
                state = "PLAY"
                selected_pos, hover_cell, hover_start, solved_at = None, None, None, None

            # ---- render -----------------------------------------------------
            if state == "CAPTURE":
                disp = cv2.resize(frame_sq, (CANVAS_SIZE, CANVAS_SIZE))
                draw_text_bar(disp, [
                    "Point your camera at a photo subject, then press SPACE to capture.",
                    f"Grid size: {n}x{n}  (press 3/4/5 to change)   q = quit",
                ])
                if fingertip:
                    x = int(fingertip[0] * CANVAS_SIZE)
                    y = int(fingertip[1] * CANVAS_SIZE)
                    draw_cursor(disp, x, y, 0)
                cv2.imshow("Finger Puzzle", disp)
                continue

            # state == PLAY
            ts = puzzle.tile_size
            disp = puzzle.render(selected_pos)

            if fingertip:
                cx = int(fingertip[0] * CANVAS_SIZE)
                cy = int(fingertip[1] * CANVAS_SIZE)
                cx = max(0, min(CANVAS_SIZE - 1, cx))
                cy = max(0, min(CANVAS_SIZE - 1, cy))
                col, row = cx // ts, cy // ts
                cell = row * puzzle.n + col

                if cell != hover_cell:
                    hover_cell = cell
                    hover_start = time.time()
                    progress = 0.0
                else:
                    elapsed = time.time() - hover_start
                    progress = elapsed / DWELL_TIME
                    if elapsed >= DWELL_TIME and solved_at is None:
                        blank = puzzle.blank_pos()
                        if selected_pos is None:
                            if cell != blank and cell in puzzle.neighbors(blank):
                                selected_pos = cell
                        else:
                            if cell == blank:
                                puzzle.try_move(selected_pos)
                                selected_pos = None
                            elif cell == selected_pos:
                                selected_pos = None
                            elif cell in puzzle.neighbors(blank):
                                selected_pos = cell
                        hover_start = time.time()  # require a fresh dwell for next action

                draw_cursor(disp, cx, cy, progress)
            else:
                hover_cell, hover_start = None, None

            status = "Picked up a tile - point at EMPTY slot to drop it" if selected_pos is not None \
                else "Point at a tile next to the empty slot to pick it up"
            draw_text_bar(disp, [
                status,
                f"Moves: {puzzle.moves}    n = new photo   r = reshuffle   q = quit",
            ])

            if puzzle.is_solved():
                if solved_at is None:
                    solved_at = time.time()
                cv2.putText(disp, "SOLVED!", (CANVAS_SIZE // 2 - 110, CANVAS_SIZE // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4, cv2.LINE_AA)
                if time.time() - solved_at > SOLVED_DISPLAY_TIME:
                    puzzle = SlidingPuzzle(frame_sq, n)  # fresh photo, fresh puzzle
                    selected_pos, hover_cell, hover_start, solved_at = None, None, None, None
            elif key == ord('n'):
                puzzle = SlidingPuzzle(frame_sq, n)
                selected_pos, hover_cell, hover_start, solved_at = None, None, None, None

            cv2.imshow("Finger Puzzle", disp)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
