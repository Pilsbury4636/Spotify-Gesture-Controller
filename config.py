"""Tunable settings: gesture mapping, timing thresholds, Spotify options."""

# ---------------------------------------------------------------------------
# Gesture -> action mapping
# ---------------------------------------------------------------------------
# Keys are the built-in labels from MediaPipe's gesture recognizer model:
#   Open_Palm, Closed_Fist, Pointing_Up, Thumb_Up, Thumb_Down, Victory, ILoveYou
# Value: (action, repeats_while_held)
# Open_Palm is left out on purpose: it is the swipe hand, so holding it does nothing.
GESTURE_ACTIONS = {
    "Thumb_Up":    ("volume_up",    True),
    "Thumb_Down":  ("volume_down",  True),
    "Victory":     ("shuffle",      False),
    "ILoveYou":    ("like",         False),
    "Closed_Fist": ("play_pause",   False),
    "Pointing_Up": ("toggle_lock",  False),
}

# Horizontal hand swipes (on the mirrored preview, so "right" is your right)
SWIPE_RIGHT_ACTION = "next"
SWIPE_LEFT_ACTION = "previous"

# Human-readable labels for the on-screen legend
ACTION_LABELS = {
    "play_pause": "Play / Pause",
    "volume_up": "Volume +",
    "volume_down": "Volume -",
    "shuffle": "Shuffle on/off",
    "like": "Add to Liked Songs",
    "mute": "Mute / Unmute",
    "toggle_lock": "Lock / Unlock gestures",
    "next": "Next track",
    "previous": "Previous track",
}

# ---------------------------------------------------------------------------
# Gesture timing (seconds) and thresholds
# ---------------------------------------------------------------------------
MIN_GESTURE_SCORE = 0.60     # ignore classifications below this confidence
HOLD_TIME = 0.55             # hold a gesture this long before it fires
HOLD_TIME_OVERRIDES = {
    "Pointing_Up": 1.2,      # lock/unlock should be deliberate
}
REPEAT_INTERVAL = 0.35       # repeat rate for held gestures (volume)
ACTION_COOLDOWN = 1.0        # min gap between two one-shot actions

STILL_WINDOW = 0.30          # hand must be roughly still over this window...
STILL_MAX_MOVE = 0.06        # ...moving less than this (fraction of frame width)

SWIPE_WINDOW = 0.40          # a swipe must happen within this time...
SWIPE_MIN_DIST = 0.22        # ...covering at least this fraction of frame width
SWIPE_MAX_DRIFT_Y = 0.15     # and staying roughly horizontal
SWIPE_MAX_GAP = 0.50         # hand may vanish (motion blur) this long mid-swipe
SWIPE_COOLDOWN = 0.9         # ignore holds and new swipes right after a swipe

# ---------------------------------------------------------------------------
# Spotify
# ---------------------------------------------------------------------------
VOLUME_STEP = 8              # percent per volume step
STATE_POLL_INTERVAL = 3.0    # seconds between "now playing" refreshes
SPOTIFY_SCOPES = [
    "user-read-playback-state",
    "user-modify-playback-state",
    "user-read-currently-playing",
    "user-library-read",
    "user-library-modify",
]

# ---------------------------------------------------------------------------
# MediaPipe model
# ---------------------------------------------------------------------------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)
MODEL_PATH = "models/gesture_recognizer.task"
