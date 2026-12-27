import io
import socket
import threading
import time
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import uvicorn
from starlette.testclient import TestClient

from video_lens_mcp import config
from video_lens_mcp.errors import VideoLensError
from video_lens_mcp.transcribe import split_at_pauses, transcribe
from video_lens_mcp.whisper_server import ModelHolder, create_app


def segment(*words):
    return SimpleNamespace(words=[SimpleNamespace(start=start, end=end, word=word) for start, end, word in words])


class FakeModel:
    def __init__(self):
        self.received = []

    def transcribe(self, path, **options):
        with wave.open(path) as file:
            self.received.append((file.getframerate(), file.getnchannels(), file.getnframes(), options))
        return iter([segment((0.5, 1.5, ' hello ')), segment((2, 3, ' '))]), \
            SimpleNamespace(language='zh', duration=2.0)


def write_wav(path, seconds=2, rate=44100):
    with wave.open(str(path), 'wb') as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(np.zeros(seconds * rate * 2, '<i2').tobytes())
    return path


@pytest.fixture
def service(monkeypatch):
    """Start a real HTTP server; only the model is replaced."""
    model = FakeModel()
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(ModelHolder(lambda: model, 60), 'fake'), port=port, log_level='error'))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        time.sleep(0.01)
    monkeypatch.setattr(config, 'WHISPER_URL', f'http://127.0.0.1:{port}/')
    yield model
    server.should_exit = True
    thread.join()


def test_client_uploads_compact_audio_and_reads_segments(service, tmp_path, monkeypatch):
    monkeypatch.setenv('HTTP_PROXY', 'http://127.0.0.1:1')  # local network requests must not use the proxy
    stages = []
    language, segments = transcribe(write_wav(tmp_path / 'a.wav'), '【Ada】Lovelace?', stages.append)
    assert language == 'zh'
    assert [(s.start, s.end, s.text) for s in segments] == [(0.5, 1.5, 'hello')]
    rate, channels, frames, options = service.received[0]
    assert (rate, channels) == (16000, 1) and abs(frames - 32000) < 400
    assert options['vad_filter'] is True and options['language'] is None
    assert options['hotwords'] == 'Ada Lovelace'
    assert stages == ['Extracting audio', 'Transcribing on the remote service']


def test_unreachable_service_is_explained(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'WHISPER_URL', 'http://127.0.0.1:1')
    with pytest.raises(VideoLensError, match='Cannot reach the transcription service'):
        transcribe(write_wav(tmp_path / 'a.wav'), '', lambda stage: None)


def test_model_is_loaded_on_demand_and_released_when_idle(tmp_path):
    loads = []
    holder = ModelHolder(lambda: loads.append(1) or FakeModel(), idle_seconds=0.2)
    path = str(write_wav(tmp_path / 'a.wav'))
    assert not holder.loaded
    holder.transcribe(path, None, None)
    holder.transcribe(path, None, None)
    holder.release_if_idle()
    assert holder.loaded and len(loads) == 1
    time.sleep(0.25)
    holder.release_if_idle()
    assert not holder.loaded
    holder.transcribe(path, None, None)
    assert len(loads) == 2


def test_api_rejects_unsupported_requests():
    with TestClient(create_app(ModelHolder(FakeModel, 60), 'fake')) as client:
        assert client.get('/health').json() == {'model': 'fake', 'loaded': False}
        assert client.post('/v1/audio/transcriptions', data={'response_format': 'verbose_json'}).status_code == 400
        response = client.post('/v1/audio/transcriptions', files={'file': ('a.wav', io.BytesIO(b'x'))},
                               data={'response_format': 'srt'})
        assert response.status_code == 400 and 'verbose_json' in response.json()['error']['message']


@pytest.mark.parametrize('words, expected', [
    ([(0, 1, '大家'), (1, 2, '好'), (2, 3, ' 本期'), (3, 4, '视频')], [(0, 2, '大家好'), (2, 4, '本期视频')]),
    ([(0, 1, ' Hello'), (1, 2, ' there.'), (2, 3, ' Next'), (3, 4, ' one')], [(0, 2, 'Hello there.'), (2, 4, 'Next one')]),
    ([(0, 2, ' before'), (2.5, 3, ' after')], [(0, 2, 'before'), (2.5, 3, 'after')]),
    ([(0, 2, ' no'), (2, 4, ' pause')], [(0, 4, 'no pause')]),
    ([(0, 0.5, ' Oh,'), (0.5, 2, ' yes')], [(0, 2, 'Oh, yes')]),
])
def test_long_segments_are_split_where_the_speaker_pauses(words, expected):
    assert [(piece.start, piece.end, piece.text) for piece in split_at_pauses(segment(*words))] == expected
