import asyncio
import json
import os
import threading
import time

import pytest
from conftest import color
from mcp import Client
from yt_dlp.extractor.bilibili import BiliBiliIE

from video_lens_mcp import config
from video_lens_mcp import library as library_module
from video_lens_mcp.frames import Visual
from video_lens_mcp.library import Video
from video_lens_mcp.reading import MAX_PAGE_CHARS, search_transcript, timeline_page
from video_lens_mcp.server import mcp
from video_lens_mcp.sources import Segment, Source, fetch_subtitles

URL = 'https://www.youtube.com/watch?v=aircAruvnKk'


def call(name, **arguments):
    async def run():
        async with Client(mcp) as client:
            return await client.call_tool(name, arguments)
    return asyncio.run(run())


def data(result):
    assert not result.is_error, result.content[0].text
    return json.loads(result.content[0].text)


def error(result):
    assert result.is_error
    return result.content[0].text


@pytest.fixture
def online(monkeypatch, make_video):
    """Simulate an online video: a red and a blue stretch with two subtitle lines."""
    path = make_video([(6, color('red')), (6, color('blue'))])

    def download(source, directory, kind):
        target = directory / f'{kind}.mp4'
        target.write_bytes(path.read_bytes())
        return target

    monkeypatch.setattr(library_module, 'fetch_info', lambda ydl, source: {
        'title': 'Test video', 'description': 'd' * 2000, 'formats': [{'acodec': 'aac'}],
        'chapters': [{'start_time': 6, 'title': 'Chapter two'}]})
    monkeypatch.setattr(library_module, 'fetch_subtitles', lambda ydl, info, use_automatic: (
        'en', [Segment(1, 2, 'This is red'), Segment(7, 8, 'This is blue')]))
    monkeypatch.setattr(library_module, 'download', download)


def test_read_a_video_from_open_to_timeline(online):
    video = data(call('open_video', source=URL))
    assert video['ready'] and video['title'] == 'Test video' and video['visual_count'] == 2
    assert video['chapters'] == [{'start': '00:06', 'title': 'Chapter two'}]
    assert video['description'].endswith('(truncated)')
    content = call('read_timeline', video_id=video['video_id']).content
    assert [item.type for item in content] == ['text', 'image', 'text', 'text', 'image', 'text', 'text']
    assert [item.text for item in content if item.type == 'text'] == [
        'Picture 00:00–00:06', '[00:01] This is red', 'Picture 00:06–00:12', '[00:07] This is blue', 'End of the selected range']
    match, = data(call('search_video', video_id=video['video_id'], query='blue'))['matches']
    assert match['time'] == '00:07'
    frames = call('get_frames', video_id=video['video_id'], times=['2', '00:08']).content
    assert [item.type for item in frames] == ['text', 'image', 'text', 'image']


@pytest.mark.parametrize('whisper_url, expected', [
    (None, ('platform subtitles', 'ai-zh')), ('http://gpu:8010', ('automatic transcription', 'zh'))])
def test_automatic_bilibili_subtitles_are_used_unless_a_gpu_service_is_set(online, monkeypatch, whisper_url, expected):
    """yt-dlp leaves out Bilibili subtitles unless asked for them, so this goes through its real extractor."""
    subtitles = {'ai-zh': [{'ext': 'srt', 'data': '1\n00:00:01,000 --> 00:00:02,000\nHello\n'}]}
    monkeypatch.setattr(BiliBiliIE, '_get_subtitles', lambda self, video_id, cid: subtitles)
    monkeypatch.setattr(library_module, 'fetch_info', lambda ydl, source: {
        'title': 'Test video', 'formats': [{'acodec': 'aac'}],
        'subtitles': ydl.get_info_extractor('BiliBili').extract_subtitles('BV1mDSJzCE8c', 1)})
    monkeypatch.setattr(library_module, 'fetch_subtitles', fetch_subtitles)
    monkeypatch.setattr(config, 'WHISPER_URL', whisper_url)
    monkeypatch.setattr(library_module, 'transcribe', lambda *args: ('zh', [Segment(1, 2, 'Transcribed')]))
    video = data(call('open_video', source='https://www.bilibili.com/video/BV1mDSJzCE8c'))
    assert (video['transcript']['origin'], video['transcript']['language']) == expected


def test_transcription_is_given_the_names_in_the_title_and_tags(online, monkeypatch, make_video):
    hints = []
    monkeypatch.setattr(library_module, 'fetch_info', lambda ydl, source: {
        'title': 'Lovelace explained', 'tags': ['Babbage', 'history'], 'formats': [{'acodec': 'aac'}]})
    monkeypatch.setattr(library_module, 'fetch_subtitles', lambda ydl, info, use_automatic: None)
    monkeypatch.setattr(library_module, 'transcribe', lambda path, hint, report: hints.append(hint) or ('en', []))
    data(call('open_video', source=URL))
    monkeypatch.setattr(library_module, 'video_info', lambda path: (5, True))
    data(call('open_video', source=str(make_video([(5, color('red'))], 'Turing talk.mp4'))))
    assert hints == ['Lovelace explained Babbage history', 'Turing talk']


def test_burst_continues_from_the_returned_start(online):
    video_id = data(call('open_video', source=URL))['video_id']
    image, following = call('get_burst', video_id=video_id, start='1', end='00:10').content
    assert image.type == 'image' and following.text == 'Next: start="00:08.20"'
    image, following = call('get_burst', video_id=video_id, start='00:08.20', end='00:10').content
    assert image.type == 'image' and following.text == 'End of the selected range'


def test_timeline_continues_from_the_returned_start(online):
    video_id = data(call('open_video', source=URL))['video_id']
    last = call('read_timeline', video_id=video_id, max_images=1).content[-1].text
    start = last.split('"')[1]
    content = call('read_timeline', video_id=video_id, start=start, include_images=False).content
    assert [item.text for item in content] == ['Picture 00:06–00:12', '[00:07] This is blue', 'End of the selected range']


def test_progress_is_reported_and_work_is_not_repeated(online, monkeypatch):
    release, calls = threading.Event(), []
    fetch_info = library_module.fetch_info

    def slow(ydl, source):
        calls.append(source)
        release.wait(10)
        return fetch_info(ydl, source)

    monkeypatch.setattr(library_module, 'fetch_info', slow)
    for _ in range(2):
        assert data(call('open_video', source=URL, wait_seconds=0))['ready'] is False
    release.set()
    assert data(call('open_video', source=URL))['ready']
    assert data(call('open_video', source=URL))['ready']
    assert len(calls) == 1


def test_failure_is_explained_and_can_be_retried(online, monkeypatch):
    download = library_module.download

    def fail(*args):
        raise library_module.VideoLensError('login required')

    monkeypatch.setattr(library_module, 'download', fail)
    assert 'login required' in error(call('open_video', source=URL))
    assert list((config.CACHE_DIR / 'videos').iterdir()) == []
    monkeypatch.setattr(library_module, 'download', download)
    assert data(call('open_video', source=URL))['ready']


def test_silent_local_video_is_read_in_place(make_video):
    path = make_video([(5, color('red'))])
    video = data(call('open_video', source=str(path)))
    assert video['transcript']['origin'] == 'no speech'
    content = call('read_timeline', video_id=video['video_id']).content
    assert content[1].type == 'image' and content[2].text == '(no speech)'
    assert [item.name for item in (config.CACHE_DIR / 'videos' / video['video_id']).iterdir()] == ['video.json']


@pytest.mark.parametrize('video_id', ['yt-unknown', '../../etc', '..', ''])
def test_unknown_video_id(video_id):
    assert 'call open_video first' in error(call('read_timeline', video_id=video_id))


def test_invalid_range(online):
    video_id = data(call('open_video', source=URL))['video_id']
    assert 'the video is 00:12 long' in error(call('read_timeline', video_id=video_id, start='1:00'))
    assert 'the video is 00:12 long' in error(call('read_timeline', video_id=video_id, start='5', end='3'))


def test_only_long_unused_videos_are_cleaned(online, library):
    video_id = data(call('open_video', source=URL))['video_id']
    directory = config.CACHE_DIR / 'videos' / video_id
    library.clean()
    assert directory.is_dir()
    old = time.time() - 8 * 86400
    os.utime(directory, (old, old))
    library.clean()
    assert not directory.exists()


def make(segments, visuals):
    return Video(Source('youtube', URL, 'yt'), visuals[-1].end, 'video.mp4', {}, [], 'subtitle', 'zh', segments, visuals)


def test_long_speech_over_one_picture_is_paged_without_loss():
    segments = [Segment(i, i + 1, 'w' * 100) for i in range(300)]
    video = make(segments, [Visual(0, 300, 298)])
    lines, start, pages = [], 0.0, 0
    while start is not None:
        page, start = timeline_page(video, start, 300, 8)
        assert sum(len(line) for item in page for line in item['lines']) < MAX_PAGE_CHARS + 200
        lines += [line for item in page for line in item['lines']]
        pages += 1
    assert pages > 1 and len(lines) == len(set(lines)) == 300


def test_search_ranks_by_number_of_keywords_and_ignores_case():
    video = make([Segment(0, 1, 'Intro to Python'), Segment(2, 3, 'other'), Segment(4, 5, 'python decorators')],
                 [Visual(0, 3, 2), Visual(3, 6, 5)])
    matches = search_transcript(video, 'PYTHON decorators')
    assert [(item['time'], item['image_time']) for item in matches] == [('00:04', '00:05'), ('00:00', '00:02')]
    assert matches[0]['context'] == ['[00:02] other', '[00:04] python decorators']


def search(texts, query):
    segments = [Segment(index, index + 1, text) for index, text in enumerate(texts)]
    return [item['time'] for item in search_transcript(make(segments, [Visual(0, len(texts), 0)]), query)]


def test_search_finds_words_split_between_segments():
    assert search(['先看一下显存', '占用的情况', '其他'], '显存占用') == ['00:00']
    assert search(['turn on the', 'rapist'], 'therapist') == []  # languages with spaces do not split words


def test_search_combines_keywords_from_neighbouring_segments():
    texts = ['learning is fun', 'x', 'x', 'the learning', 'rate is high', 'x']
    assert search(texts, 'learning rate') == ['00:03', '00:00']
