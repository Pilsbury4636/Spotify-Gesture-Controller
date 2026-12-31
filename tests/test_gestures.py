"""Run with:  python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C  # noqa: E402
from gestures import GestureInterpreter, HandObservation  # noqa: E402

FPS = 30
DT = 1 / FPS


def run(interp, frames, t0=0.0):
    """frames: list of (gesture, x, y) or None. Returns (events, end_time)."""
    events, t = [], t0
    for f in frames:
        obs = None if f is None else HandObservation(f[0], 0.9, f[1], f[2])
        events += interp.update(obs, t)
        t += DT
    return events, t


def hold(gesture, seconds, x=0.5, y=0.5):
    return [(gesture, x, y)] * int(seconds * FPS)


class GestureTests(unittest.TestCase):
    def test_fist_hold_fires_once(self):
        ev, _ = run(GestureInterpreter(), hold("Closed_Fist", 3))
        self.assertEqual(ev, ["play_pause"])

    def test_open_palm_waits_for_swipe(self):
        frames = hold("Open_Palm", 5, x=0.3) + [None] * 9 + hold("Open_Palm", 5, x=0.7)
        ev, _ = run(GestureInterpreter(), frames)
        self.assertEqual(ev, ["next"])

    def test_short_hold_does_not_fire(self):
        ev, _ = run(GestureInterpreter(), hold("Closed_Fist", 0.5))
        self.assertEqual(ev, [])

    def test_volume_repeats_while_held(self):
        ev, _ = run(GestureInterpreter(), hold("Thumb_Up", 2))
        # fires at ~0.57 s, then every ~0.37 s (frame-quantised) -> 4 times in 2 s
        self.assertEqual(ev, ["volume_up"] * 4)

    def test_low_confidence_ignored(self):
        interp = GestureInterpreter()
        t, ev = 0.0, []
        for _ in range(60):
            ev += interp.update(HandObservation("Thumb_Up", 0.3, 0.5, 0.5), t)
            t += DT
        self.assertEqual(ev, [])

    def test_swipe_right_and_left(self):
        right = [("None", 0.2 + 0.03 * i, 0.5) for i in range(12)]   # 0.36 across in 0.4 s
        ev, t = run(GestureInterpreter(), right)
        self.assertEqual(ev, ["next"])
        left = [("Open_Palm", 0.8 - 0.03 * i, 0.5) for i in range(12)]
        ev, _ = run(GestureInterpreter(), left)
        self.assertEqual(ev, ["previous"])

    def test_slow_drift_is_not_swipe(self):
        drift = [("None", 0.2 + 0.004 * i, 0.5) for i in range(120)]  # 0.48 over 4 s
        ev, _ = run(GestureInterpreter(), drift)
        self.assertEqual(ev, [])

    def test_raise_palm_then_swipe_does_not_pause(self):
        frames = hold("Open_Palm", 0.5) + [("Open_Palm", 0.5 + 0.03 * i, 0.5) for i in range(12)] \
            + hold("Open_Palm", 0.5, x=0.85)
        ev, _ = run(GestureInterpreter(), frames)
        self.assertEqual(ev, ["next"])

    def test_moving_hand_delays_hold(self):
        wobble = [("Victory", 0.5 + (0.05 if i % 2 else -0.05), 0.5) for i in range(60)]
        ev, _ = run(GestureInterpreter(), wobble)
        self.assertEqual(ev, [])

    def test_lock_blocks_other_gestures(self):
        interp = GestureInterpreter()
        ev, t = run(interp, hold("Pointing_Up", 1.5))
        self.assertEqual(ev, ["toggle_lock"])
        self.assertTrue(interp.locked)
        ev, t = run(interp, [None] * 5 + hold("Closed_Fist", 2) + hold("Thumb_Up", 2), t)
        self.assertEqual(ev, [])
        ev, t = run(interp, [None] * 5 + hold("Pointing_Up", 1.5), t)
        self.assertEqual(ev, ["toggle_lock"])
        self.assertFalse(interp.locked)

    def test_hand_lost_resets_hold(self):
        frames = hold("Victory", 0.4) + [None] * 3 + hold("Victory", 0.4)
        ev, _ = run(GestureInterpreter(), frames)
        self.assertEqual(ev, [])

    def test_swipe_survives_brief_tracking_loss(self):
        for lost in (3, 9, 14):  # frames at 30 fps, up to ~0.47 s
            for x0, x1, want in ((0.3, 0.7, "next"), (0.7, 0.3, "previous")):
                frames = hold("Open_Palm", 0.5, x=x0) + [None] * lost + hold("Open_Palm", 0.4, x=x1)
                ev, _ = run(GestureInterpreter(), frames)
                self.assertEqual(ev, [want], (lost, want))

    def test_tracking_loss_is_not_always_a_swipe(self):
        for lost, x1 in ((30, 0.7), (9, 0.32)):  # gone too long / barely moved
            frames = hold("Open_Palm", 0.5, x=0.3) + [None] * lost + hold("Open_Palm", 0.4, x=x1)
            ev, _ = run(GestureInterpreter(), frames)
            self.assertEqual(ev, [])

    def test_other_gestures_do_not_swipe(self):
        fist = [("Closed_Fist", 0.3 + 0.04 * i, 0.5) for i in range(12)]
        ev, _ = run(GestureInterpreter(), fist)
        self.assertEqual(ev, [])
        hands = hold("Thumb_Down", 0.3, x=0.3) + [None] * 9 + hold("Thumb_Up", 0.4, x=0.7)
        ev, _ = run(GestureInterpreter(), hands)  # one hand lowered, the other raised
        self.assertEqual(ev, [])

    def test_flickering_slow_drift_is_not_swipe(self):
        drift = [None if i % 2 else ("Open_Palm", 0.2 + 0.4 * i / 30, 0.5) for i in range(31)]
        ev, _ = run(GestureInterpreter(), drift)
        self.assertEqual(ev, [])

    def test_cooldown_between_one_shots(self):
        frames = hold("Victory", 0.6) + hold("ILoveYou", 0.6)
        ev, _ = run(GestureInterpreter(), frames)
        self.assertEqual(ev, ["shuffle"])  # ILoveYou is inside the 1 s cooldown


if __name__ == "__main__":
    unittest.main()
