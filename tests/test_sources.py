import json

import pytest

from video_lens_mcp.errors import VideoLensError
from video_lens_mcp.sources import fetch_subtitles, parse_json3, parse_srt, resolve_source
from video_lens_mcp.timecode import format_time, parse_time


@pytest.mark.parametrize('url, key', [
    ('https://www.youtube.com/watch?v=aircAruvnKk&t=30s', 'yt-aircAruvnKk'),
    ('https://youtu.be/aircAruvnKk?si=x', 'yt-aircAruvnKk'),
    ('https://m.youtube.com/shorts/aircAruvnKk', 'yt-aircAruvnKk'),
    ('https://www.bilibili.com/video/BV1mDSJzCE8c/?spm=1', 'bili-BV1mDSJzCE8c-p1'),
    ('https://www.bilibili.com/video/BV1mDSJzCE8c?p=3', 'bili-BV1mDSJzCE8c-p3'),
    ('https://www.bilibili.com/list/watchlater/?bvid=BV1mDSJzCE8c', 'bili-BV1mDSJzCE8c-p1'),
    ('https://www.bilibili.com/video/av170001', 'bili-av170001-p1'),
])
def test_same_video_has_the_same_id(url, key):
    assert resolve_source(url).key == key


@pytest.mark.parametrize('url', [
    'https://example.com/watch?v=aircAruvnKk', 'https://youtube.com.evil.com/watch?v=aircAruvnKk',
    'https://notbilibili.com/video/BV1mDSJzCE8c', 'http://127.0.0.1/video/BV1mDSJzCE8c',
    'https://www.youtube.com/@3blue1brown', 'https://www.youtube.com/watch?v=../../etc',
    'https://www.bilibili.com/video/BV1mDSJzCE8c?p=../1', 'relative.mp4', '/missing.mp4',
])
def test_other_sites_and_non_video_links_are_rejected(url):
    with pytest.raises(VideoLensError):
        resolve_source(url)


def test_changed_local_file_gets_a_new_id(tmp_path):
    path = tmp_path / 'a.mp4'
    path.write_bytes(b'1')
    first = resolve_source(str(path))
    path.write_bytes(b'22')
    assert first.platform == 'local' and resolve_source(str(path)).key != first.key


def test_json3_joins_words_and_skips_empty_events():
    text = json.dumps({'events': [
        {'tStartMs': 1200, 'dDurationMs': 2000, 'segs': [{'utf8': 'All right,\n'}, {'utf8': 'so'}]},
        {'tStartMs': 2000, 'segs': [{'utf8': '\n'}]}, {'tStartMs': 0},
    ]})
    assert [(s.start, s.end, s.text) for s in parse_json3(text)] == [(1.2, 3.2, 'All right, so')]


def test_srt():
    text = '1\r\n00:00:01,500 --> 00:00:03,000\r\nfirst line\r\nsecond line\r\n\r\n2\r\n01:00:00,000 --> 01:00:01,000\r\nthe end\r\n'
    assert [(s.start, s.end, s.text) for s in parse_srt(text)] == [(1.5, 3.0, 'first line second line'), (3600, 3601, 'the end')]


def srt(text):
    return [{'ext': 'srt', 'data': f'1\n00:00:00,000 --> 00:00:01,000\n{text}\n'}]


@pytest.mark.parametrize('info, expected', [
    ({'language': 'en', 'subtitles': {'ar': srt('ar'), 'zh': srt('zh'), 'en-US': srt('en')}}, ('en-US', 'en')),
    ({'language': 'ja', 'subtitles': {'en': srt('translation'), 'zh': srt('translation')},
      'automatic_captions': {'ja-orig': srt('original')}}, ('ja', 'original')),
    ({'subtitles': {'es': srt('translation')}, 'automatic_captions': {'en-orig': srt('original')}}, ('en', 'original')),
    ({'language': 'ja', 'subtitles': {'en': srt('translation')}}, None),
    ({'subtitles': {'fr': srt('only one')}}, ('fr', 'only one')),
    ({'subtitles': {'danmaku': srt('danmaku'), 'ai-zh': srt('subtitle')}}, ('ai-zh', 'subtitle')),
    ({'automatic_captions': {'zh': srt('machine translation'), 'en-orig': srt('original')}}, ('en', 'original')),
    ({'automatic_captions': {'zh': srt('machine translation')}}, None),
    ({'subtitles': {'danmaku': srt('danmaku')}}, None),
])
def test_original_language_is_preferred_over_translations(info, expected):
    result = fetch_subtitles(None, info, use_automatic=True)
    assert (result and (result[0], result[1][0].text)) == expected


@pytest.mark.parametrize('info, expected', [
    ({'subtitles': {'ai-zh': srt('automatic'), 'zh-CN': srt('manual')}}, ('zh-CN', 'manual')),
    ({'subtitles': {'ai-zh': srt('automatic'), 'en': srt('translation')}}, None),
    ({'language': 'en', 'subtitles': {'en': srt('manual')}, 'automatic_captions': {'en-orig': srt('automatic')}}, ('en', 'manual')),
    ({'automatic_captions': {'en-orig': srt('automatic')}}, None),
])
def test_automatic_subtitles_can_be_left_out(info, expected):
    result = fetch_subtitles(None, info, use_automatic=False)
    assert (result and (result[0], result[1][0].text)) == expected


@pytest.mark.parametrize('value, seconds', [('90', 90), ('01:30', 90), ('1:02:03', 3723), ('273.42', 273.42)])
def test_parse_time(value, seconds):
    assert parse_time(value) == seconds
    assert parse_time(format_time(seconds)) == int(seconds)


@pytest.mark.parametrize('value', ['', 'abc', '-1', '1:2:3:4', 'nan', 'inf'])
def test_invalid_time(value):
    with pytest.raises(VideoLensError, match='Invalid time'):
        parse_time(value)
