import spotipy
from spotipy.oauth2 import SpotifyOAuth
import os
import sys
import json
import webbrowser
from requests import get
from json.decoder import JSONDecodeError
import spotipy.util as util
from dotenv import load_dotenv
import base64
from requests import post
from spotipy.oauth2 import SpotifyOAuth


load_dotenv()
client_id = os.getenv("CLIENT_ID")
client_secret = os.getenv("CLIENT_SECRET")
redirect_uri = os.getenv("SPOTIPY_REDIRECT_URI")

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(client_id,
                                               client_secret,
                                               redirect_uri,
                                               scope="user-read-playback-state user-read-currently-playing user-modify-playback-state"))


def get_current_playback():
    current_playback = sp.current_playback()
    return current_playback

def start_playback():
    sp.start_playback()
    return "Playback started"

def pause_playback():
    sp.pause_playback()
    return "Playback paused"

print(pause_playback())