import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from video_lens_mcp import comments
from video_lens_mcp.errors import VideoLensError
from video_lens_mcp.sources import Source

BILIBILI = Source('bilibili', 'https://www.bilibili.com/video/BV1mDSJzCE8c?p=1', 'bili-BV1mDSJzCE8c-p1')
YOUTUBE = Source('youtube', 'https://www.youtube.com/watch?v=aircAruvnKk', 'yt-aircAruvnKk')


def reply(rpid, message, mid=1, replies=()):
    return {'rpid': rpid, 'mid': mid, 'member': {'uname': f'user{mid}'}, 'content': {'message': message},
            'like': 5, 'ctime': 1700000000, 'rcount': len(replies), 'replies': list(replies)}


@pytest.fixture
def bilibili(monkeypatch):
    """Simulate the Bilibili API; pages holds the top-level comments page by page."""
    state = SimpleNamespace(pages=[], top=None, cookies=[], code=0, total=100)

    def read_url(ydl, url, headers=None):
        if 'web-interface/view?bvid=BV1mDSJzCE8c' in url:
            data = {'aid': 42}
        elif 'v2/reply' in url:
            assert 'oid=42' in url
            page = int(url.split('pn=')[1].split('&')[0])
            data = {'upper': {'mid': 9, 'top': state.top if page == 1 else None}, 'page': {'acount': state.total},
                    'replies': state.pages[page - 1] if page <= len(state.pages) else None}
            return json.dumps({'code': state.code, 'message': 'error', 'data': data})
        else:
            return b''
        return json.dumps({'code': 0, 'data': data})

    @contextmanager
    def open_ydl(**options):
        yield SimpleNamespace(cookiejar=[SimpleNamespace(name=name) for name in state.cookies])

    monkeypatch.setattr(comments, 'read_url', read_url)
    monkeypatch.setattr(comments, 'open_ydl', open_ydl)
    return state


def test_bilibili_marks_pinned_uploader_and_replies(bilibili):
    pinned = reply(1, 'Correction: the formula at minute 3 is missing a minus sign', mid=9)
    bilibili.top = pinned
    bilibili.pages = [[pinned, reply(2, 'Useful', replies=[reply(3, 'Thanks', mid=9)])]]
    result = comments.read_comments(BILIBILI, 10)
    first, second = result['comments']
    assert first['pinned'] and first['is_uploader'] and 'Correction' in first['text']
    assert 'is_uploader' not in second and second['replies'][0]['is_uploader']
    assert result['total_on_site'] == 100
    assert 'Without a login' in result['note']


def test_bilibili_reads_pages_until_limit_when_logged_in(bilibili):
    bilibili.cookies = ['SESSDATA']
    bilibili.pages = [[reply(page * 20 + i, f'comment {page * 20 + i}') for i in range(20)] for page in range(5)]
    result = comments.read_comments(BILIBILI, 50)
    assert [item['text'] for item in result['comments']] == [f'comment {i}' for i in range(50)]
    assert 'note' not in result


def test_query_also_matches_replies(bilibili):
    bilibili.pages = [[reply(1, 'Nice'), reply(2, 'Where is the link?', replies=[reply(3, 'It is on GitHub')]), reply(4, 'Haha')]]
    result = comments.read_comments(BILIBILI, 10, 'github')
    assert [item['text'] for item in result['comments']] == ['Where is the link?']
    assert result['scanned'] == 3


def test_bilibili_errors_are_explained(bilibili):
    bilibili.code = 12002
    with pytest.raises(VideoLensError, match='turned off comments'):
        comments.read_comments(BILIBILI, 10)
    bilibili.code = -412
    with pytest.raises(VideoLensError, match='-412'):
        comments.read_comments(BILIBILI, 10)


def test_youtube_groups_nested_replies(monkeypatch):
    def raw(id, parent, text, **extra):
        return {'id': id, 'parent': parent, 'text': text, 'author': '@a', 'timestamp': 1700000000, **extra}

    @contextmanager
    def open_ydl(**options):
        assert options['getcomments']
        yield SimpleNamespace(extract_info=lambda *args, **kwargs: {'comments': [
            raw('A', 'root', 'top-level', like_count=9, is_pinned=True), raw('A.1', 'A', 'reply', author_is_uploader=True),
            raw('A.2', 'A.1', 'nested reply'), raw('B', 'root', 'another', like_count=None),
        ]})

    monkeypatch.setattr(comments, 'open_ydl', open_ydl)
    first, second = comments.read_comments(YOUTUBE, 10)['comments']
    assert first['pinned'] and [item['text'] for item in first['replies']] == ['reply', 'nested reply']
    assert first['replies'][0]['is_uploader'] and second['likes'] == 0


def test_local_file_has_no_comments():
    with pytest.raises(VideoLensError, match='Local files have no comments'):
        comments.read_comments(Source('local', '/a.mp4', 'local-1'), 10)
