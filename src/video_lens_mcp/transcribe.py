"""Transcribe videos without subtitles using Whisper, locally by default or on a remote GPU service if configured."""
import io
import re
import threading
import wave
from pathlib import Path
from typing import Callable, Iterator

import httpx2
import numpy as np

from . import config
from .errors import VideoLensError
from .sources import Segment

SAMPLE_RATE = 16000
# Skip silence so the model does not invent text where nobody speaks. The default threshold of 0.5 misses speech over music.
VOICE_FILTER = {'vad_filter': True, 'vad_parameters': {'threshold': 0.1}}
MIN_PIECE_SECONDS = 1.5
PAUSE_SECONDS = 0.2
# Transcription uses the whole CPU, so run one at a time.
_lock = threading.Lock()


def transcribe(path: Path, hint: str, report: Callable[[str], None]) -> tuple[str, list[Segment]]:
    """Return (language, segments).

    hint is text likely to contain the names spoken in the video, to help Whisper spell them.
    report updates the progress message.
    """
    # Symbols such as 【】 in the hint make large-v3 output a few repeated characters instead of the speech.
    hint = ' '.join(re.findall(r'\w+', hint))
    return _remote(path, hint, report) if config.WHISPER_URL else _local(path, hint, report)


def split_at_pauses(item) -> Iterator[Segment]:
    """Split a Whisper segment with word timestamps into short pieces, so that speech lines up with the picture.

    With a hint, Whisper tends to put many sentences into one segment.
    """
    piece = []
    for word in item.words:
        if piece and piece[-1].end - piece[0].start >= MIN_PIECE_SECONDS and _is_break(piece[-1], word):
            yield _piece(piece)
            piece = []
        piece.append(word)
    if piece:
        yield _piece(piece)


def _is_break(previous, word) -> bool:
    # Chinese has no spaces between words, so Whisper writes one only where a phrase ends.
    phrase_end = word.word.startswith(' ') and re.search(r'[\u3040-\u30ff\u3400-\u9fff]$', previous.word)
    return bool(phrase_end) or word.start - previous.end >= PAUSE_SECONDS or previous.word.endswith(tuple('.,?!。，？！、'))


def _piece(words: list) -> Segment:
    return Segment(words[0].start, words[-1].end, ''.join(word.word for word in words).strip())


def _local(path: Path, hint: str, report: Callable[[str], None]) -> tuple[str, list[Segment]]:
    from faster_whisper import WhisperModel
    report(f'Preparing transcription (first use downloads the Whisper {config.WHISPER_MODEL} model)')
    with _lock:
        model = WhisperModel(config.WHISPER_MODEL, device=config.WHISPER_DEVICE,
                             compute_type='int8' if config.WHISPER_DEVICE == 'cpu' else 'default')
        items, info = model.transcribe(str(path), hotwords=hint, word_timestamps=True, **VOICE_FILTER)
        segments = []
        for item in items:
            segments += [piece for piece in split_at_pauses(item) if piece.text]
            report(f'Transcribing {min(item.end / info.duration, 1):.0%}')
        return info.language, segments


def _remote(path: Path, hint: str, report: Callable[[str], None]) -> tuple[str, list[Segment]]:
    report('Extracting audio')
    audio = _wav(path)
    report('Transcribing on the remote service')
    url = f"{config.WHISPER_URL.rstrip('/')}/v1/audio/transcriptions"
    try:
        # The service is on the local network, so skip the system proxy. Long videos queue and take time: allow a long read timeout.
        with httpx2.Client(trust_env=False, timeout=httpx2.Timeout(60, connect=5, read=3600)) as client:
            response = client.post(url, files={'file': ('audio.wav', audio, 'audio/wav')},
                                   data={'model': 'whisper-1', 'response_format': 'verbose_json', 'prompt': hint})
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
