"""Transcribe videos without subtitles using Whisper, locally by default or on a remote GPU service if configured."""
import io
import threading
import wave
from pathlib import Path
from typing import Callable

import httpx2
import numpy as np

from . import config
from .errors import VideoLensError
from .sources import Segment

SAMPLE_RATE = 16000
# Skip silence so the model does not invent text where nobody speaks. The default threshold of 0.5 misses speech over music.
VOICE_FILTER = {'vad_filter': True, 'vad_parameters': {'threshold': 0.1}}
# Transcription uses the whole CPU, so run one at a time.
_lock = threading.Lock()


def transcribe(path: Path, report: Callable[[str], None]) -> tuple[str, list[Segment]]:
    """Return (language, segments); report updates the progress message."""
    return _remote(path, report) if config.WHISPER_URL else _local(path, report)


def _local(path: Path, report: Callable[[str], None]) -> tuple[str, list[Segment]]:
    from faster_whisper import WhisperModel
    report(f'Preparing transcription (first use downloads the Whisper {config.WHISPER_MODEL} model)')
    with _lock:
        model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                             compute_type='int8' if config.WHISPER_DEVICE == 'cpu' else 'default')
        items, info = model.transcribe(str(path), **VOICE_FILTER)
        segments = []
        for item in items:
            text = item.text.strip()
            if text:
                segments.append(Segment(item.start, item.end, text))
            report(f'Transcribing {min(item.end / info.duration, 1):.0%}')
        return info.language, segments


def _remote(path: Path, report: Callable[[str], None]) -> tuple[str, list[Segment]]:
    report('Extracting audio')
    audio = _wav(path)
    report('Transcribing on the remote service')
    url = f"{config.WHISPER_URL.rstrip('/')}/v1/audio/transcriptions"
    try:
        # The service is on the local network, so skip the system proxy. Long videos queue and take time: allow a long read timeout.
        with httpx2.Client(trust_env=False, timeout=httpx2.Timeout(60, connect=5, read=3600)) as client:
            response = client.post(url, files={'file': ('audio.wav', audio, 'audio/wav')},
                                   data={'model': 'whisper-1', 'response_format': 'verbose_json'})
    except httpx2.TransportError as error:
        raise VideoLensError(f'Cannot reach the transcription service at {config.WHISPER_URL}. '
                             f'Check that the computer is on and the service is running ({error})') from error
    if response.is_error:
        raise VideoLensError(f'The transcription service returned error {response.status_code}: {response.text[:300]}')
    result = response.json()
    return result['language'], [Segment(item['start'], item['end'], item['text'].strip())
                                for item in result['segments'] if item['text'].strip()]


def _wav(path: Path) -> bytes:
    """Upload only the 16 kHz mono audio that Whisper needs, not the whole video."""
    from faster_whisper import decode_audio
    samples = (np.clip(decode_audio(str(path), SAMPLE_RATE), -1, 1) * 32767).astype('<i2')
    output = io.BytesIO()
    with wave.open(output, 'wb') as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes(samples.tobytes())
    return output.getvalue()
