"""Control Spotify with hand gestures from your webcam.

Run:  python app.py            (uses SPOTIFY_CLIENT_ID from .env)
      python app.py --dry-run  (test gestures without Spotify)

Keys in the preview window:  q / Esc quit,  h toggle help,  l lock/unlock
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

import config as C
from gestures import GestureInterpreter, HandObservation
from spotify_control import DryRunController, SpotifyController, SpotifyWorker

ROOT = Path(__file__).resolve().parent
WINDOW = "Spotify Gesture Control"
HAND_CONNECTIONS = [(c.start, c.end) for c in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS]
PALM_POINTS = (0, 5, 9, 13, 17)  # wrist + finger base joints

GREEN = (96, 215, 30)    # Spotify green (BGR)
WHITE = (255, 255, 255)
GREY = (170, 170, 170)
RED = (60, 60, 230)


# --------------------------------------------------------------------- setup
def ensure_model(path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading gesture model to {path} ...")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(C.MODEL_URL, tmp)
    tmp.replace(path)
    return path


def create_recognizer(model_path: Path):
    vision = mp.tasks.vision
    options = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    return vision.GestureRecognizer.create_from_options(options)


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    cap = None
    if sys.platform == "win32":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # opens much faster on Windows
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Try --camera 1, or close apps using the webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def build_controller(dry_run: bool):
    if dry_run:
        return DryRunController()
    client_id = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
    redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback").strip()
    if not client_id:
        sys.exit("SPOTIFY_CLIENT_ID is not set. Copy .env.example to .env and fill it in "
                 "(see README.md), or run with --dry-run to test gestures only.")
    if "localhost" in redirect_uri:
        sys.exit("Spotify no longer accepts 'localhost' redirect URIs; use http://127.0.0.1:8888/callback")
    controller = SpotifyController(client_id, redirect_uri, cache_path=str(ROOT / ".spotify_cache"))
    print("Connecting to Spotify (a browser window opens the first time) ...")
    try:
        print(f"Logged in as {controller.login()}")
    except Exception as e:
        sys.exit(f"Spotify login failed: {e}")
    return controller


# ------------------------------------------------------------------ vision
def observe(result) -> tuple[HandObservation | None, list | None]:
    if not result.hand_landmarks:
        return None, None
    lms = result.hand_landmarks[0]
    gesture, score = "None", 0.0
    if result.gestures and result.gestures[0]:
        top = result.gestures[0][0]
        gesture, score = top.category_name or "None", float(top.score or 0.0)
    x = sum(lms[i].x for i in PALM_POINTS) / len(PALM_POINTS)
    y = sum(lms[i].y for i in PALM_POINTS) / len(PALM_POINTS)
    return HandObservation(gesture, score, x, y), lms


# ----------------------------------------------------------------- drawing
class TextRenderer:
    """Unicode-capable text (song titles!) via Pillow, cached per string."""

    def __init__(self) -> None:
        self._fonts: dict[int, ImageFont.ImageFont] = {}
        self._cache: dict[tuple, np.ndarray] = {}

    def _font(self, size: int):
        if size not in self._fonts:
            font = None
            for name in ("segoeuib.ttf", "segoeui.ttf", "arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
                try:
                    font = ImageFont.truetype(name, size)
                    break
                except OSError:
                    continue
            self._fonts[size] = font or ImageFont.load_default(size=size)
        return self._fonts[size]

    def render(self, text: str, size: int, color: tuple[int, int, int]) -> np.ndarray:
        key = (text, size, color)
        if key not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            font = self._font(size)
            l, t, r, b = font.getbbox(text or " ", stroke_width=2)
            img = Image.new("RGBA", (r - l + 4, b - t + 4), (0, 0, 0, 0))
            rgb = (color[2], color[1], color[0])  # BGR -> RGB
            ImageDraw.Draw(img).text((2 - l, 2 - t), text, font=font, fill=rgb + (255,),
                                     stroke_width=2, stroke_fill=(0, 0, 0, 255))
            self._cache[key] = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
        return self._cache[key]

    def draw(self, frame, text, org, size=22, color=WHITE, anchor="left") -> int:
        """Draws text with its top-left (or top-centre) at org. Returns width."""
        sprite = self.render(text, size, color)
        h, w = sprite.shape[:2]
        x, y = org
        if anchor == "center":
            x -= w // 2
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
        if x1 <= x0 or y1 <= y0:
            return w
        crop = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
        alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
        roi = frame[y0:y1, x0:x1]
        roi[:] = (crop[:, :, :3] * alpha + roi * (1 - alpha)).astype(np.uint8)
        return w


def shade(frame, x0, y0, x1, y1, strength=0.55):
    roi = frame[y0:y1, x0:x1]
    roi[:] = (roi * (1 - strength)).astype(np.uint8)


def draw_hand(frame, lms, color):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lms]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 4, WHITE, -1, cv2.LINE_AA)


def draw_hud(frame, text: TextRenderer, worker: SpotifyWorker, interp: GestureInterpreter,
             toast: tuple[str, float], show_help: bool, fps: float):
    h, w = frame.shape[:2]
    st = worker.state
    status = interp.status

    # Top bar: now playing
    shade(frame, 0, 0, w, 64)
    if st.track:
        prefix = "Playing:" if st.is_playing else "Paused:"
        text.draw(frame, f"{prefix}  {st.track}", (14, 6), 24, WHITE)
        sub = st.artist + (f"   on {st.device_name}" if st.device_name else "")
        text.draw(frame, sub, (16, 36), 17, GREY)
    else:
        text.draw(frame, "Nothing playing" if st.connected else "Spotify", (14, 6), 24, WHITE)
        text.draw(frame, "Open Spotify on any device, then hold up a fist",
                  (16, 36), 17, GREY)
    right = []
    if st.volume is not None:
        right.append(f"Vol {st.volume}%")
    if st.shuffle:
        right.append("Shuffle")
    right.append(f"{fps:.0f} fps")
    sprite_w = text.render("   ".join(right), 17, GREY).shape[1]
    text.draw(frame, "   ".join(right), (w - sprite_w - 14, 22), 17, GREY)

    # Current gesture + hold progress
    if status.gesture != "None":
        label = status.gesture.replace("_", " ")
        if status.action:
            label += f"  ->  {C.ACTION_LABELS.get(status.action, status.action)}"
        shade(frame, 10, 76, 10 + 430, 76 + 52)
        text.draw(frame, label, (20, 80), 20, WHITE)
        bar_w = int(400 * status.hold_progress)
        cv2.rectangle(frame, (20, 112), (420, 120), (80, 80, 80), -1)
        if bar_w:
            cv2.rectangle(frame, (20, 112), (20 + bar_w, 120),
                          GREY if status.cooling_down else GREEN, -1)

    # Lock banner
    if interp.locked:
        shade(frame, 0, h - 54, w, h, 0.65)
        text.draw(frame, "GESTURES LOCKED  -  hold Pointing Up (or press L) to unlock",
                  (w // 2, h - 44), 20, RED, anchor="center")

    # Toast: most recent of local feedback / Spotify response
    msg, t = toast
    if worker.last_message_time > t:
        msg, t = worker.last_message, worker.last_message_time
    if msg and time.time() - t < 2.5:
        text.draw(frame, msg, (w // 2, int(h * 0.72)), 32, GREEN, anchor="center")

    # Help / legend
    if show_help:
        rows = [(g.replace("_", " "), C.ACTION_LABELS[a]) for g, (a, _) in C.GESTURE_ACTIONS.items()]
        rows += [("Swipe right", C.ACTION_LABELS[C.SWIPE_RIGHT_ACTION]),
                 ("Swipe left", C.ACTION_LABELS[C.SWIPE_LEFT_ACTION]),
                 ("Keys", "H help   L lock   Q quit")]
        top = h - 70 - 24 * len(rows)
        shade(frame, 10, top - 8, 400, top + 24 * len(rows) + 4)
        for i, (name, desc) in enumerate(rows):
            text.draw(frame, name, (20, top + 24 * i), 17, GREEN)
            text.draw(frame, desc, (170, top + 24 * i), 17, WHITE)
    else:
        text.draw(frame, "H: help", (14, h - 30), 15, GREY)


# -------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--dry-run", action="store_true", help="recognise gestures without calling Spotify")
    parser.add_argument("--debug", action="store_true", help="verbose logging")
    args = parser.parse_args()

    os.chdir(ROOT)
    load_dotenv(ROOT / ".env")
    logging.basicConfig(level=logging.DEBUG if args.debug else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    controller = build_controller(args.dry_run)
    worker = SpotifyWorker(controller)
    worker.start()

    recognizer = create_recognizer(ensure_model(ROOT / C.MODEL_PATH))
    cap = open_camera(args.camera, args.width, args.height)
    interp = GestureInterpreter()
    text = TextRenderer()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    show_help = True
    toast: tuple[str, float] = ("Show your hand to the camera", time.time())
    start = time.monotonic()
    last_ts = -1
    fps, fps_t, fps_n = 0.0, time.monotonic(), 0
    failures = 0

    print("Running. Focus the preview window and press Q to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    print("Camera stopped sending frames.")
                    break
                time.sleep(0.02)
                continue
            failures = 0
            frame = cv2.flip(frame, 1)  # mirror, so moving right looks like right

            ts = int((time.monotonic() - start) * 1000)
            ts = max(ts, last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = recognizer.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            obs, lms = observe(result)

            for event in interp.update(obs, time.monotonic()):
                if event == "toggle_lock":
                    toast = ("Gestures locked" if interp.locked else "Gestures unlocked", time.time())
                else:
                    toast = (C.ACTION_LABELS.get(event, event) + " ...", time.time())
                    worker.submit(event)

            if lms is not None:
                draw_hand(frame, lms, RED if interp.locked else GREEN)

            fps_n += 1
            if time.monotonic() - fps_t >= 1.0:
                fps, fps_t, fps_n = fps_n / (time.monotonic() - fps_t), time.monotonic(), 0

            draw_hud(frame, text, worker, interp, toast, show_help, fps)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("h"), ord("H")):
                show_help = not show_help
            if key in (ord("l"), ord("L")):
                interp.locked = not interp.locked
                toast = ("Gestures locked" if interp.locked else "Gestures unlocked", time.time())
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the X button
    except KeyboardInterrupt:
        pass
    finally:
        worker.stop()
        cap.release()
        recognizer.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
