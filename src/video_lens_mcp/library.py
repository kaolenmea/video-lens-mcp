"""Local cache of processed videos, and background processing jobs."""
import json
import logging
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from .errors import VideoLensError
from .frames import Visual, find_visuals, video_info
from .sources import Segment, Source, download, fetch_info, fetch_subtitles, open_ydl
from .transcribe import transcribe

logger = logging.getLogger(__name__)

KEEP_DAYS = 7
DETAILS = ('title', 'uploader', 'upload_date', 'view_count', 'like_count', 'comment_count', 'description')


@dataclass
class Video:
    source: Source
    duration: float
    media: str  # video file that frames are taken from; local files are referenced in place
    details: dict
    chapters: list[dict]
    transcript_origin: str  # subtitle / whisper / none
    language: str | None
    segments: list[Segment]
    visuals: list[Visual]

    @classmethod
    def load(cls, directory: Path) -> 'Video':
        data = json.loads((directory / 'video.json').read_text(encoding='utf-8'))
        data['source'] = Source(**data['source'])
        data['segments'] = [Segment(**item) for item in data['segments']]
        data['visuals'] = [Visual(**item) for item in data['visuals']]
        return cls(**data)

    @property
    def path(self) -> Path:
        return config.CACHE_DIR / 'videos' / self.source.key / self.media


@dataclass
class Job:
    stage: str = 'Queued'
    done: threading.Event = field(default_factory=threading.Event)
    error: Exception | None = None


class Library:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='video')

    def _directory(self, key: str) -> Path:
        return config.CACHE_DIR / 'videos' / key

    def find(self, key: str) -> Video | None:
        directory = self._directory(key)
        if Path(key).name != key or not (directory / 'video.json').is_file():
            return None
        directory.touch()  # record the last use for cleanup
        return Video.load(directory)

    def get(self, video_id: str) -> Video:
        video = self.find(video_id)
        if video is None:
            raise VideoLensError(f'No processed video {video_id}; call open_video first')
        return video

    def open(self, source: Source, wait: float) -> Video | str:
        """Return the processed video, or the current progress if the wait times out while the job keeps running."""
        with self._lock:
            job = self._jobs.get(source.key)
            if job is None:
                video = self.find(source.key)
                if video:
                    return video
                job = self._jobs[source.key] = Job()
                self._pool.submit(self._run, source, job)
        if not job.done.wait(wait):
            return job.stage
        with self._lock:
            self._jobs.pop(source.key, None)  # allow resubmitting after a failure
        if job.error:
            raise job.error
        return self.get(source.key)

    def _run(self, source: Source, job: Job):
        try:
            self._prepare(source, job)
        except Exception as error:
            logger.exception('Processing failed: %s', source.location)
            job.error = error
        finally:
            job.done.set()

    def _prepare(self, source: Source, job: Job):
        parent = config.CACHE_DIR / 'videos'
        parent.mkdir(parents=True, exist_ok=True)
        # Work in a temporary directory and rename it when done, so failures and concurrent processes leave nothing half-finished.
        with tempfile.TemporaryDirectory(prefix='.tmp-', dir=parent, ignore_cleanup_errors=True) as temporary:
            directory = Path(temporary) / 'video'
            directory.mkdir()
            video = (self._prepare_local if source.platform == 'local' else self._prepare_online)(source, directory, job)
            (directory / 'video.json').write_text(json.dumps(asdict(video), ensure_ascii=False), encoding='utf-8')
            try:
                directory.rename(self._directory(source.key))
            except OSError:
                if self.find(source.key) is None:  # a real error unless another process finished first
                    raise

    def _prepare_local(self, source: Source, directory: Path, job: Job) -> Video:
        path = Path(source.location)
        duration, has_audio = video_info(path)
        origin, language, segments = self._transcribe(path, path.stem, job) if has_audio else ('none', None, [])
        return Video(source, duration, str(path), {'title': path.stem}, [], origin, language, segments,
                     self._visuals(path, duration, job))

    def _prepare_online(self, source: Source, directory: Path, job: Job) -> Video:
        job.stage = 'Reading video details and subtitles'
        with open_ydl(writesubtitles=True) as ydl:
            info = fetch_info(ydl, source)
            # Automatic subtitles often misspell names. The GPU service does better because it is given the title and tags,
            # but the small model used locally by default does not.
            subtitles = fetch_subtitles(ydl, info, use_automatic=not config.WHISPER_URL)
        job.stage = 'Downloading video'
        media = download(source, directory, 'video')
        duration, _ = video_info(media)
        if subtitles:
            origin, (language, segments) = 'subtitle', subtitles
        elif all(item.get('acodec') == 'none' for item in info['formats']):
            origin, language, segments = 'none', None, []
        else:
            job.stage = 'Downloading audio'
            audio = download(source, directory, 'audio')
            hint = ' '.join([info['title'], *(info.get('tags') or [])])
            origin, language, segments = self._transcribe(audio, hint, job)
            audio.unlink()
        return Video(source, duration, media.name, {key: info.get(key) for key in DETAILS},
                     [{'start': item['start_time'], 'title': item['title']} for item in info.get('chapters') or []],
                     origin, language, segments, self._visuals(media, duration, job))

    @staticmethod
    def _transcribe(path: Path, hint: str, job: Job) -> tuple[str, str, list[Segment]]:
        def report(stage: str):
            job.stage = stage

        language, segments = transcribe(path, hint, report)
        return 'whisper' if segments else 'none', language, segments

    @staticmethod
    def _visuals(path: Path, duration: float, job: Job) -> list[Visual]:
        job.stage = 'Detecting picture changes'
        return find_visuals(path, duration)

    def clean(self):
        """Delete videos that have not been used for a while, to save disk space."""
        parent = config.CACHE_DIR / 'videos'
        if not parent.is_dir():
            return
        expired = time.time() - KEEP_DAYS * 86400
        for directory in parent.iterdir():
            if directory.stat().st_mtime < expired:
                shutil.rmtree(directory)
