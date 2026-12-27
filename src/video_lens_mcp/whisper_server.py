"""Whisper transcription service for a computer with a GPU, compatible with OpenAI's /v1/audio/transcriptions.

It has no authentication: open its port only to trusted machines.
"""
import argparse
import importlib.util
import logging
import os
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .transcribe import VOICE_FILTER, split_at_pauses

logger = logging.getLogger(__name__)


class ModelHolder:
    """Load the model on demand and free its VRAM when idle; transcribes one file at a time."""

    def __init__(self, load: Callable, idle_seconds: float):
        self._load = load
        self._idle_seconds = idle_seconds
        self._lock = threading.Lock()
        self._model = None
        self._last_used = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def transcribe(self, path: str, language: str | None, prompt: str | None) -> dict:
        with self._lock:
            if self._model is None:
                started = time.monotonic()
                self._model = self._load()
                logger.info('Model loaded in %.1f s', time.monotonic() - started)
            started = time.monotonic()
            try:
                # large-v3 tends to get stuck repeating itself when given previous text, so treat each window independently.
                # The prompt is passed as hotwords because initial_prompt would then only affect the first window.
                items, info = self._model.transcribe(
                    path, language=language, hotwords=prompt, word_timestamps=True, condition_on_previous_text=False,
                    **VOICE_FILTER)
                segments = [{'id': index, 'start': piece.start, 'end': piece.end, 'text': piece.text}
                            for index, piece in enumerate(piece for item in items for piece in split_at_pauses(item))]
            finally:
                self._last_used = time.monotonic()
            logger.info('Transcribed %.0f s of audio in %.1f s', info.duration, time.monotonic() - started)
            return {'task': 'transcribe', 'language': info.language, 'duration': info.duration,
                    'text': ' '.join(item['text'] for item in segments), 'segments': segments}

    def release_if_idle(self) -> None:
        # The lock is held during transcription; skip in that case.
        if self._lock.acquire(blocking=False):
            try:
                if self._model is not None and time.monotonic() - self._last_used >= self._idle_seconds:
                    self._model = None
                    logger.info('Idle for too long; released the model')
            finally:
                self._lock.release()


def create_app(holder: ModelHolder, model_name: str, check_seconds: float = 15) -> Starlette:
    async def transcribe(request: Request) -> JSONResponse:
        async with request.form() as form:
            upload = form.get('file')
            if upload is None or isinstance(upload, str):
                return _error('Missing audio file: file')
            if form.get('response_format') != 'verbose_json':
                return _error('Only response_format=verbose_json is supported')
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'audio'
                with path.open('wb') as file:
                    while chunk := await upload.read(1024 * 1024):
                        file.write(chunk)
                return JSONResponse(await run_in_threadpool(
                    holder.transcribe, str(path), form.get('language'), form.get('prompt')))

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({'model': model_name, 'loaded': holder.loaded})

    @asynccontextmanager
    async def lifespan(app):
        stopped = threading.Event()

        def watch():
            while not stopped.wait(check_seconds):
                holder.release_if_idle()

        threading.Thread(target=watch, daemon=True).start()
        yield
        stopped.set()

    return Starlette(lifespan=lifespan, routes=[
        Route('/v1/audio/transcriptions', transcribe, methods=['POST']),
        Route('/health', health),
    ])


def _error(message: str) -> JSONResponse:
    return JSONResponse({'error': {'message': message, 'type': 'invalid_request_error'}}, status_code=400)


def _expose_cuda_libraries() -> None:
    """Let CTranslate2 find the CUDA libraries installed by pip on Windows."""
    root = Path(next(iter(importlib.util.find_spec('nvidia').submodule_search_locations)))
    directories = [str(path) for path in root.glob('*/bin')]
    os.environ['PATH'] = os.pathsep.join([*directories, os.environ['PATH']])


def main():
    parser = argparse.ArgumentParser(description='Whisper transcription service')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--model', default='large-v3')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--compute-type', default='float16')
    parser.add_argument('--idle-minutes', type=float, default=10, help='release VRAM after this many idle minutes')
    parser.add_argument('--log-file', help='log file; logs go to the terminal by default')
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, filename=options.log_file, encoding='utf-8' if options.log_file else None,
                        format='%(asctime)s %(levelname)s %(message)s')
    if sys.platform == 'win32' and options.device == 'cuda':
        _expose_cuda_libraries()

    def load():
        from faster_whisper import WhisperModel
        return WhisperModel(options.model, device=options.device, compute_type=options.compute_type)

    holder = ModelHolder(load, options.idle_minutes * 60)
    uvicorn.run(create_app(holder, options.model), host=options.host, port=options.port, log_config=None)


if __name__ == '__main__':
    main()
