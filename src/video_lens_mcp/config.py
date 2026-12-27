"""Runtime configuration, all from environment variables."""
import os
from pathlib import Path

import platformdirs

CACHE_DIR = Path(os.environ.get('VIDEO_LENS_CACHE') or platformdirs.user_cache_dir('video-lens-mcp'))
WHISPER_MODEL = os.environ.get('VIDEO_LENS_WHISPER_MODEL', 'small')
WHISPER_DEVICE = os.environ.get('VIDEO_LENS_WHISPER_DEVICE', 'cpu')
# When set, use a remote transcription service (see whisper_server), which then decides the two settings above.
WHISPER_URL = os.environ.get('VIDEO_LENS_WHISPER_URL')
# Login, one of the two: a cookies.txt in Netscape format, or a browser name (chrome, edge, firefox, safari, ...).
COOKIES_FILE = os.environ.get('VIDEO_LENS_COOKIES_FILE')
COOKIES_FROM_BROWSER = os.environ.get('VIDEO_LENS_COOKIES_FROM_BROWSER')
