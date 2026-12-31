"""Turns per-frame hand observations into discrete control events.

Pure logic with no camera or MediaPipe dependency, so it can be unit-tested
with synthetic data.

Rules:
  * A static gesture must be held (with the hand roughly still) for HOLD_TIME
    before it fires. One-shot actions fire once per hold; repeating actions
    (volume) keep firing every REPEAT_INTERVAL while held.
  * A fast horizontal movement of the palm is a swipe (next / previous).
    Right after a swipe, holds are ignored briefly so the swiping hand
    doesn't also trigger a gesture.
  * Pointing_Up (held longer) locks/unlocks all other gestures.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import config as C


@dataclass
class HandObservation:
    gesture: str      # MediaPipe label, e.g. "Open_Palm", or "None"
    score: float      # classifier confidence 0..1
    x: float          # palm centre, normalised 0..1 in the (mirrored) frame
    y: float


@dataclass
class InterpreterStatus:
    gesture: str = "None"
    action: str | None = None     # action the current gesture maps to
    hold_progress: float = 0.0    # 0..1 progress toward firing
    locked: bool = False
    cooling_down: bool = False


class GestureInterpreter:
    def __init__(self) -> None:
        self.trail: deque[tuple[float, float, float]] = deque()
        self.locked = False
        self.status = InterpreterStatus()
        self._candidate: str | None = None
        self._since = 0.0
        self._fire_count = 0
        self._last_fire = -math.inf
        self._last_oneshot = -math.inf
        self._last_swipe = -math.inf
        self._lost_at: float | None = None  # first frame without a hand

    # ------------------------------------------------------------------ API
    def update(self, obs: HandObservation | None, now: float) -> list[str]:
        """Feed one frame's observation (None = no hand). Returns new events."""
        if obs is None:
            if self._lost_at is None:
                self._lost_at = now
            self._reset_candidate(None, now)
            self._set_status("None", None, 0.0)
            return []

        if self._lost_at is not None:
            # Fast hands blur and drop out: don't count a short gap as swipe time,
            # unless the hand barely moved (flickering tracking, not a swipe).
            gap = now - self._lost_at
            jumped = self.trail and abs(obs.x - self.trail[-1][1]) >= C.SWIPE_MIN_DIST / 2
            if jumped and gap <= C.SWIPE_MAX_GAP:
                self.trail = deque((t + gap, x, y) for t, x, y in self.trail)
            self._lost_at = None
        self._prune(now)

        label = obs.gesture if obs.score >= C.MIN_GESTURE_SCORE else "None"
        self.trail.append((now, obs.x, obs.y))

        # 1) Swipes take priority over holds, but a hand showing another gesture can't swipe.
        swipe = None if label in C.GESTURE_ACTIONS else self._detect_swipe(now)
        if swipe:
            self._last_swipe = now
            self.trail.clear()
            self.trail.append((now, obs.x, obs.y))
            self._reset_candidate(None, now)
            self._set_status(label, swipe, 0.0)
            return [] if self.locked else [swipe]

        if now - self._last_swipe < C.SWIPE_COOLDOWN:
            self._reset_candidate(None, now)
            self._set_status(label, None, 0.0, cooling=True)
            return []

        # 2) Static gesture holds.
        if label != self._candidate:
            self._reset_candidate(label, now)

        mapping = C.GESTURE_ACTIONS.get(label)
        if mapping is None:
            self._set_status(label, None, 0.0)
            return []
        action, repeats = mapping

        if self.locked and action != "toggle_lock":
            self._set_status(label, action, 0.0)
            return []

        events: list[str] = []
        hold_needed = C.HOLD_TIME_OVERRIDES.get(label, C.HOLD_TIME)

        if self._fire_count == 0:
            # Initial fire: hand must be held still; moving restarts the timer.
            if not self._is_still(now):
                self._since = now
            held = now - self._since
            progress = min(1.0, held / hold_needed)
            cooling = (not repeats) and (now - self._last_oneshot < C.ACTION_COOLDOWN)
            if held >= hold_needed and not cooling:
                events.append(self._fire(action, repeats, now))
                progress = 1.0
            self._set_status(label, action, progress, cooling=cooling)
        else:
            if repeats and now - self._last_fire >= C.REPEAT_INTERVAL:
                events.append(self._fire(action, repeats, now))
            self._set_status(label, action, 1.0)

        return events

    # -------------------------------------------------------------- helpers
    def _fire(self, action: str, repeats: bool, now: float) -> str:
        self._fire_count += 1
        self._last_fire = now
        if not repeats:
            self._last_oneshot = now
        if action == "toggle_lock":
            self.locked = not self.locked
        return action

    def _reset_candidate(self, label: str | None, now: float) -> None:
        self._candidate = label
        self._since = now
        self._fire_count = 0

    def _prune(self, now: float) -> None:
        horizon = max(C.SWIPE_WINDOW, C.STILL_WINDOW)
        while self.trail and now - self.trail[0][0] > horizon:
            self.trail.popleft()

    def _is_still(self, now: float) -> bool:
        pts = [(x, y) for t, x, y in self.trail if now - t <= C.STILL_WINDOW]
        if len(pts) < 2:
            return True
        xs, ys = zip(*pts)
        return (max(xs) - min(xs)) < C.STILL_MAX_MOVE and (max(ys) - min(ys)) < C.STILL_MAX_MOVE

    def _detect_swipe(self, now: float) -> str | None:
        if now - self._last_swipe < C.SWIPE_COOLDOWN:
            return None
        pts = [(t, x, y) for t, x, y in self.trail if now - t <= C.SWIPE_WINDOW]
        if len(pts) < 3:
            return None
        _, x0, y0 = pts[0]
        _, x1, y1 = pts[-1]
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) < C.SWIPE_MIN_DIST or abs(dy) > C.SWIPE_MAX_DRIFT_Y:
            return None
        return C.SWIPE_RIGHT_ACTION if dx > 0 else C.SWIPE_LEFT_ACTION

    def _set_status(self, gesture: str, action: str | None, progress: float,
                    cooling: bool = False) -> None:
        self.status = InterpreterStatus(gesture, action, progress, self.locked, cooling)
