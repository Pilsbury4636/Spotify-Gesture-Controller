"""Spotify Web API control (via Spotipy), run on a background thread so the
camera loop never waits on the network."""

from __future__ import annotations

import dataclasses
import logging
import queue
import threading
import time
from dataclasses import dataclass

import requests
import spotipy
from spotipy.cache_handler import CacheFileHandler
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyPKCE

import config as C

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PlaybackState:
    connected: bool = False
    is_playing: bool = False
    track: str = ""
    artist: str = ""
    track_uri: str | None = None
    volume: int | None = None
    supports_volume: bool = True
    shuffle: bool = False
    device_name: str = ""
    device_id: str | None = None


class NoDeviceError(Exception):
    pass


class SpotifyController:
    """Thin wrapper around Spotipy with one method per gesture action."""

    def __init__(self, client_id: str, redirect_uri: str, cache_path: str = ".spotify_cache"):
        auth = SpotifyPKCE(
            client_id=client_id,
            redirect_uri=redirect_uri,
            scope=" ".join(C.SPOTIFY_SCOPES),
            cache_handler=CacheFileHandler(cache_path=cache_path),
            open_browser=True,
        )
        self.sp = spotipy.Spotify(auth_manager=auth, requests_timeout=6, retries=1)
        self.state = PlaybackState()
        self._volume_before_mute: int | None = None

    # ------------------------------------------------------------ session
    def login(self) -> str:
        """Forces the OAuth flow (opens a browser the first time)."""
        me = self.sp.current_user() or {}
        return me.get("display_name") or me.get("id") or "Spotify user"

    def refresh(self) -> PlaybackState:
        pb = self.sp.current_playback()
        if not pb:
            self.state = PlaybackState(connected=True)
            return self.state
        device = pb.get("device") or {}
        item = pb.get("item") or {}
        if item.get("type") == "episode":
            artist = (item.get("show") or {}).get("name", "")
        else:
            artist = ", ".join(a.get("name", "") for a in item.get("artists", []))
        self.state = PlaybackState(
            connected=True,
            is_playing=bool(pb.get("is_playing")),
            track=item.get("name", ""),
            artist=artist,
            track_uri=item.get("uri"),
            volume=device.get("volume_percent"),
            supports_volume=device.get("supports_volume", True),
            shuffle=bool(pb.get("shuffle_state")),
            device_name=device.get("name", ""),
            device_id=device.get("id"),
        )
        return self.state

    # ------------------------------------------------------------ actions
    def execute(self, action: str) -> str:
        handler = getattr(self, f"_do_{action}", None)
        if handler is None:
            return f"Unknown action: {action}"
        try:
            return handler()
        except NoDeviceError as e:
            return str(e)
        except SpotifyException as e:
            if e.http_status == 404 and action in ("play_pause", "next", "previous"):
                # No active device: wake one up and retry once.
                try:
                    self._activate_device()
                    return handler()
                except NoDeviceError as e2:
                    return str(e2)
                except SpotifyException as e2:
                    return self._describe_error(e2)
            return self._describe_error(e)
        except requests.exceptions.RequestException:
            return "Network error talking to Spotify"

    def _do_play_pause(self) -> str:
        st = self.refresh()
        if st.device_id is None:
            self._activate_device(start_playing=True)
            return "Playing"
        if st.is_playing:
            self.sp.pause_playback()
            self._set(is_playing=False)
            return "Paused"
        self.sp.start_playback()
        self._set(is_playing=True)
        return "Playing"

    def _do_next(self) -> str:
        self.sp.next_track()
        return "Next track"

    def _do_previous(self) -> str:
        self.sp.previous_track()
        return "Previous track"

    def _do_volume_up(self) -> str:
        return self._change_volume(+C.VOLUME_STEP)

    def _do_volume_down(self) -> str:
        return self._change_volume(-C.VOLUME_STEP)

    def _do_mute(self) -> str:
        st = self.state if self.state.volume is not None else self.refresh()
        if not st.supports_volume or st.volume is None:
            return "This device doesn't allow remote volume control"
        if st.volume > 0:
            self._volume_before_mute = st.volume
            self.sp.volume(0)
            self._set(volume=0)
            return "Muted"
        restore = self._volume_before_mute or 50
        self.sp.volume(restore)
        self._set(volume=restore)
        return f"Unmuted ({restore}%)"

    def _do_shuffle(self) -> str:
        st = self.refresh()
        new = not st.shuffle
        self.sp.shuffle(new)
        self._set(shuffle=new)
        return f"Shuffle {'on' if new else 'off'}"

    def _do_like(self) -> str:
        st = self.refresh()
        uri = st.track_uri
        if not uri or not uri.startswith("spotify:track:"):
            return "Nothing to like right now"
        # Feb 2026 Web API: /me/tracks was replaced by /me/library (takes URIs).
        saved = self.sp._get("me/library/contains", uris=uri)
        if isinstance(saved, list) and saved and saved[0]:
            return f"Already liked: {st.track}"
        self.sp._put("me/library", uris=uri)
        return f"Liked: {st.track}"

    def _do_toggle_lock(self) -> str:
        return ""  # handled by the gesture interpreter; nothing to send

    # ------------------------------------------------------------ helpers
    def _change_volume(self, delta: int) -> str:
        st = self.state if self.state.volume is not None else self.refresh()
        if st.device_id is None:
            return "No active Spotify device"
        if not st.supports_volume or st.volume is None:
            return "This device doesn't allow remote volume control"
        new = max(0, min(100, st.volume + delta))
        if new != st.volume:
            self.sp.volume(new)
            self._set(volume=new)
        return f"Volume {new}%"

    def _activate_device(self, start_playing: bool = False) -> None:
        devices = (self.sp.devices() or {}).get("devices", [])
        if not devices:
            raise NoDeviceError("No Spotify device found: open Spotify on your PC or phone")
        # Prefer an already-active device, then this computer, then anything.
        devices.sort(key=lambda d: (not d.get("is_active"), d.get("type") != "Computer"))
        target = devices[0]
        self.sp.transfer_playback(target["id"], force_play=start_playing)
        time.sleep(0.4)  # give Spotify a moment to switch
        self.refresh()

    def _set(self, **changes) -> None:
        self.state = dataclasses.replace(self.state, **changes)

    @staticmethod
    def _describe_error(e: SpotifyException) -> str:
        if e.http_status == 401:
            return "Spotify login expired: restart the app"
        if e.http_status == 403:
            return "Spotify refused: needs Premium, or not allowed on this device"
        if e.http_status == 404:
            return "No active Spotify device: start playing something first"
        if e.http_status == 429:
            return "Rate limited by Spotify: slow down"
        return f"Spotify error {e.http_status}: {e.msg}"


class DryRunController:
    """Stand-in used with --dry-run: logs actions without calling Spotify."""

    def __init__(self) -> None:
        self.state = PlaybackState(connected=False, track="(dry run)", volume=50)

    def login(self) -> str:
        return "dry run"

    def refresh(self) -> PlaybackState:
        return self.state

    def execute(self, action: str) -> str:
        label = C.ACTION_LABELS.get(action, action)
        log.info("[dry run] %s", label)
        return f"[dry run] {label}"


class SpotifyWorker(threading.Thread):
    """Runs actions from a queue and polls now-playing info periodically."""

    MAX_PENDING = 4  # drop extra queued actions instead of building a backlog

    def __init__(self, controller) -> None:
        super().__init__(daemon=True, name="spotify-worker")
        self.controller = controller
        self._queue: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._last_poll = 0.0
        self.last_message = ""
        self.last_message_time = 0.0

    @property
    def state(self) -> PlaybackState:
        return self.controller.state

    def submit(self, action: str) -> None:
        if self._queue.qsize() < self.MAX_PENDING:
            self._queue.put(action)

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                action = self._queue.get(timeout=0.2)
            except queue.Empty:
                action = None
            if action is not None:
                msg = self.controller.execute(action)
                if msg:
                    self.last_message, self.last_message_time = msg, time.time()
                if action in ("next", "previous"):
                    # Refresh "now playing" ~0.8 s later, once Spotify has switched.
                    self._last_poll = time.time() - C.STATE_POLL_INTERVAL + 0.8
            if time.time() - self._last_poll >= C.STATE_POLL_INTERVAL:
                self._last_poll = time.time()
                try:
                    self.controller.refresh()
                except Exception as e:  # keep the worker alive no matter what
                    log.debug("refresh failed: %s", e)
