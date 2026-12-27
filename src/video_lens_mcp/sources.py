"""Identify video sources and fetch their details, subtitles and media with yt-dlp."""
import hashlib
import json
import logging
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp
from yt_dlp.networking import Request
from yt_dlp.utils import DownloadError

from . import config
from .errors import VideoLensError

logger = logging.getLogger(__name__)

YOUTUBE_ID = r'[0-9A-Za-z_-]{11}'
IGNORED_SUBTITLES = {'danmaku', 'live_chat'}


@dataclass(frozen=True)
class Source:
    platform: str  # youtube / bilibili / local
    location: str  # normalized URL or absolute local path
    key: str       # cache directory name, also the public video_id


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _on_domain(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f'.{domain}')


def resolve_source(value: str) -> Source:
    value = value.strip()
    url = urlparse(value)
    if url.scheme not in ('http', 'https'):
        return _local_source(value)
    host = url.hostname or ''
    if _on_domain(host, 'b23.tv'):
        with urllib.request.urlopen(urllib.request.Request(
                value, method='HEAD', headers={'User-Agent': 'Mozilla/5.0'}), timeout=15) as response:
            value = response.url
        url = urlparse(value)
        host = url.hostname or ''
    if _on_domain(host, 'youtube.com') or host == 'youtu.be':
        return _youtube_source(url, value)
    if _on_domain(host, 'bilibili.com'):
        return _bilibili_source(url, value)
    raise VideoLensError('Unsupported site. Provide a YouTube or Bilibili video URL, or the absolute path of a local video file')


def _youtube_source(url, value: str) -> Source:
    candidate = parse_qs(url.query).get('v', [''])[0]
    if not candidate:
        match = re.fullmatch(rf'/(?:(?:shorts|live|embed)/)?({YOUTUBE_ID})/?', url.path)
        candidate = match.group(1) if match else ''
    if not re.fullmatch(YOUTUBE_ID, candidate):
        raise VideoLensError(f'Not a link to a single YouTube video: {value}')
    return Source('youtube', f'https://www.youtube.com/watch?v={candidate}', f'yt-{candidate}')


def _bilibili_source(url, value: str) -> Source:
    query = parse_qs(url.query)
    match = re.search(r'\b(BV[0-9A-Za-z]{10}|av\d+)\b', f"{url.path} {query.get('bvid', [''])[0]}")
    if not match:
        raise VideoLensError(f'Not a link to a single Bilibili video: {value}')
    part = query.get('p', ['1'])[0]
    if not re.fullmatch(r'[1-9]\d*', part):
        raise VideoLensError(f'Invalid part number: {part}')
    video = match.group(1)
    return Source('bilibili', f'https://www.bilibili.com/video/{video}?p={part}', f'bili-{video}-p{part}')


def _local_source(value: str) -> Source:
    path = Path(value).expanduser()
    if not path.is_absolute() or not path.is_file():
        raise VideoLensError(f'Local file not found: {value} (an absolute path is required)')
    path = path.resolve()
    stat = path.stat()
    digest = hashlib.sha256(f'{path}\0{stat.st_size}\0{stat.st_mtime_ns}'.encode()).hexdigest()
    return Source('local', str(path), f'local-{digest[:16]}')


class _YdlLogger:
    """With stdio, standard output belongs to the MCP protocol, so all yt-dlp output goes to the log."""

    def debug(self, message):
        logger.debug(message)

    def warning(self, message):
        logger.info(message)

    def error(self, message):
        logger.info(message)


def open_ydl(**options) -> yt_dlp.YoutubeDL:
    if config.COOKIES_FILE:
        options['cookiefile'] = config.COOKIES_FILE
    if config.COOKIES_FROM_BROWSER:
        options['cookiesfrombrowser'] = (config.COOKIES_FROM_BROWSER,)
    return yt_dlp.YoutubeDL({
        'logger': _YdlLogger(),
        'noprogress': True,
        'noplaylist': True,
        'cachedir': str(config.CACHE_DIR / 'yt-dlp'),
        'js_runtimes': {'deno': {}, 'node': {}},
        'retries': 3,
        'fragment_retries': 3,
        'socket_timeout': 30,
        # Video and audio are downloaded separately and never merged, so ffmpeg does not need to be installed.
        'fixup': 'never',
        **options,
    })


def readable_error(error: DownloadError) -> VideoLensError:
    return VideoLensError(re.sub(r'^ERROR:\s*', '', yt_dlp.utils.remove_terminal_sequences(str(error))))


def fetch_info(ydl: yt_dlp.YoutubeDL, source: Source) -> dict:
    try:
        info = ydl.extract_info(source.location, download=False)
    except DownloadError as error:
        raise readable_error(error) from error
    if info.get('is_live'):
        raise VideoLensError('This live stream has not ended yet and cannot be read')
    return info


def download(source: Source, directory: Path, kind: str) -> Path:
    """Download the video (up to 720p) or audio track and return the file path."""
    choice = {
        'video': {'format': 'bv*/b', 'format_sort': ['res:720', 'vcodec:h264']},
        'audio': {'format': 'ba/b', 'format_sort': ['abr:64']},
    }[kind]
    with open_ydl(outtmpl=str(directory / f'{kind}.%(ext)s'), **choice) as ydl:
        try:
            info = ydl.extract_info(source.location)
        except DownloadError as error:
            raise readable_error(error) from error
    return Path(info['requested_downloads'][0]['filepath'])


def read_url(ydl: yt_dlp.YoutubeDL, url: str, headers: dict | None = None) -> bytes:
    with ydl.urlopen(Request(url, headers=headers or {})) as response:
        return response.read()


def fetch_subtitles(ydl: yt_dlp.YoutubeDL, info: dict, use_automatic: bool) -> tuple[str, list[Segment]] | None:
    """Prefer manual subtitles in the original language, then automatic ones if allowed; translations are not used."""
    manual = {key: value for key, value in (info.get('subtitles') or {}).items() if key not in IGNORED_SUBTITLES}
    automatic = info.get('automatic_captions') or {}
    automatic_original = next((key for key in automatic if key.endswith('-orig')), None)
    original = info.get('language') or automatic_original
    if original:
        track = _find_language(manual, [original.split('-')[0]])
    else:
        # Nothing tells the original language, so take the likeliest manual track.
        track = _find_language(manual, ['zh', 'ai-zh', 'en']) or next(iter(manual), None)
    tracks = manual
    if track is None:
        track, tracks = automatic_original, automatic
    if track is None:
        return None
    # Bilibili lists its automatic subtitles among the manual ones, as 'ai-zh' and the like.
    if not use_automatic and (tracks is automatic or track.startswith('ai-')):
        return None
    formats = {item['ext']: item for item in tracks[track]}
    for extension, parse in (('json3', parse_json3), ('srt', parse_srt)):
        if extension in formats:
            item = formats[extension]
            text = item.get('data') or read_url(ydl, item['url']).decode('utf-8')
            segments = parse(text)
            return (track.removesuffix('-orig'), segments) if segments else None
    return None


def _find_language(tracks: dict, languages: list[str]) -> str | None:
    for language in languages:
        for key in tracks:
            if key == language or key.startswith(f'{language}-'):
                return key
    return None


def parse_json3(text: str) -> list[Segment]:
    segments = []
    for event in json.loads(text)['events']:
        words = ' '.join(''.join(part.get('utf8', '') for part in event.get('segs', [])).split())
        if words:
            start = event['tStartMs'] / 1000
            segments.append(Segment(start, start + event.get('dDurationMs', 0) / 1000, words))
    return segments


def parse_srt(text: str) -> list[Segment]:
    def seconds(value: str) -> float:
        hour, minute, second = value.replace(',', '.').split(':')
        return int(hour) * 3600 + int(minute) * 60 + float(second)

    segments = []
    for block in re.split(r'\n\s*\n', text.replace('\r\n', '\n').strip()):
        match = re.search(r'(\d+:\d+:\d+[,.]\d+)\s*-->\s*(\d+:\d+:\d+[,.]\d+)[^\n]*\n(.*)', block, re.S)
        if match and match.group(3).strip():
            segments.append(Segment(seconds(match.group(1)), seconds(match.group(2)), ' '.join(match.group(3).split())))
    return segments
