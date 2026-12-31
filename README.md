# Spotify Gesture Control

Control Spotify with hand gestures from your webcam. MediaPipe's gesture recognizer classifies your hand every frame, a small state machine turns that into deliberate actions (holds, repeats, swipes), and Spotipy sends them to the Spotify Web API on a background thread.

## Gestures

| Gesture | Action |
|---|---|
| Closed fist (hold) | Play / pause |
| Swipe open palm right / left | Next / previous track |
| Thumb up / down (hold) | Volume up / down, repeats while held |
| Victory (✌) | Shuffle on/off |
| ILoveYou (🤟) | Add current song to Liked Songs |
| Pointing up (hold ~1.2 s) | Lock / unlock all other gestures |

Keys in the preview window: `H` help overlay, `L` lock, `Q` or `Esc` quit.

Change any mapping or timing in `config.py`.

## Requirements

- Windows, macOS or Linux with a webcam
- Python 3.10 to 3.12 recommended
- **Spotify Premium** (the Web API only allows playback control for Premium accounts, and since Feb 2026 Development Mode apps also need a Premium owner)
- Spotify open on some device (PC app, phone, web player)

## Setup

1. **Create a Spotify app** at <https://developer.spotify.com/dashboard>
   - Redirect URI: `http://127.0.0.1:8888/callback` (Spotify rejects `localhost`)
   - API: tick **Web API**
   - Copy the **Client ID** (no secret needed; the app uses PKCE)

2. **Install** (PowerShell, in this folder):
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   copy .env.example .env
   ```
   Then put your Client ID in `.env`.

3. **Run**:
   ```powershell
   python app.py
   ```
   The first run downloads the gesture model (~8 MB) and opens a browser to log in to Spotify. The token is cached in `.spotify_cache`, so later runs start straight away.

### Useful flags

```
python app.py --dry-run     # test gestures without Spotify
python app.py --camera 1    # pick another webcam
python app.py --width 640 --height 480   # faster on slower machines
```

## How it works

- `app.py`: camera loop, MediaPipe `GestureRecognizer` (Tasks API, VIDEO mode), overlay drawing
- `gestures.py`: turns per-frame labels into events. A gesture must be held still before it fires; one-shot actions have a cooldown; a fast horizontal palm movement is a swipe, and holds are ignored right after a swipe so swiping doesn't also trigger a gesture
- `spotify_control.py`: Spotipy wrapper plus a worker thread, so network calls never freeze the video. If no device is active it transfers playback to an available one (preferring your PC)
- `config.py`: mappings, thresholds, scopes

Tests for the gesture logic: `python -m unittest discover tests`

## Troubleshooting

| Problem | Fix |
|---|---|
| `INVALID_CLIENT: Invalid redirect URI` | The URI in `.env` must exactly match the one in the dashboard |
| "needs Premium" / 403 | Playback control requires Spotify Premium |
| "No Spotify device found" | Open Spotify somewhere and play anything once |
| Volume does nothing | Some devices (often phones) don't allow remote volume |
| Gestures fire by accident | Lock with Pointing Up, or raise `HOLD_TIME` / `MIN_GESTURE_SCORE` |
| `module 'mediapipe' has no attribute 'solutions'` | You're running old tutorial code; this app uses the Tasks API, which works on current MediaPipe |
| Camera won't open | Close other apps using it or try `--camera 1` |
