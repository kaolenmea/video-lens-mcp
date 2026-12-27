"""Read comments: top comments, pinned comments, creator comments and replies."""
import json
from datetime import datetime, timezone

from yt_dlp.utils import DownloadError

from .errors import VideoLensError
from .reading import count_matches, keywords
from .sources import Source, open_ydl, read_url, readable_error

REPLIES_PER_COMMENT = 3
# YouTube needs one request per comment for replies and rejects too many, so only the top comments get replies.
YOUTUBE_MAX_REPLIES = 30
# Keyword searches filter this many top comments.
SEARCH_SCAN = 200
BILIBILI_PAGE = 20


def read_comments(source: Source, limit: int, query: str = '') -> dict:
    scan = max(limit, SEARCH_SCAN) if query else limit
    if source.platform == 'youtube':
        total, comments, note = _youtube(source, scan)
    elif source.platform == 'bilibili':
        total, comments, note = _bilibili(source, scan)
    else:
        raise VideoLensError('Local files have no comments')
    result = {'scanned': len(comments)}
    if total is not None:
        result['total_on_site'] = total
    if note:
        result['note'] = note
    if query:
        words = keywords(query)
        comments = [item for item in comments
                    if any(count_matches(text['text'], words) for text in (item, *item['replies']))]
    return {**result, 'comments': comments[:limit]}


def _comment(author, text, likes, timestamp, is_uploader, pinned=False) -> dict:
    item = {'author': author, 'text': text, 'likes': likes or 0,
            'date': datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()}
    if is_uploader:
        item['is_uploader'] = True
    if pinned:
        item['pinned'] = True
    return item


def _youtube(source: Source, limit: int) -> tuple[None, list[dict], str | None]:
    amounts = [limit + YOUTUBE_MAX_REPLIES, limit, YOUTUBE_MAX_REPLIES, REPLIES_PER_COMMENT]
    options = {'max_comments': [str(amount) for amount in amounts], 'comment_sort': ['top']}
    with open_ydl(getcomments=True, extractor_args={'youtube': options}) as ydl:
        try:
            info = ydl.extract_info(source.location, download=False)
        except DownloadError as error:
            raise readable_error(error) from error
    threads = {}
    for raw in info.get('comments') or []:
        item = _comment(raw['author'], raw['text'], raw.get('like_count'), raw['timestamp'],
                        raw.get('author_is_uploader'), raw.get('is_pinned'))
        if raw['parent'] == 'root':
            threads[raw['id']] = {**item, 'replies': []}
        else:
            # The parent of a nested reply looks like 'commentID.replyID'; attach it to the top-level comment.
            threads[raw['parent'].split('.')[0]]['replies'].append(item)
    # Here yt-dlp's comment_count is the number fetched, not the total on the site, so no total is returned.
    return None, list(threads.values()), None if threads else 'There are no comments, or the creator turned them off'


def _bilibili(source: Source, limit: int) -> tuple[int, list[dict], str | None]:
    headers = {'Referer': source.location}
    video = source.location.rsplit('/', 1)[1].split('?')[0]
    with open_ydl() as ydl:
        def api(path: str) -> dict:
            data = json.loads(read_url(ydl, f'https://api.bilibili.com/x/{path}', headers))
            if data['code'] == 12002:
                raise VideoLensError('The creator turned off comments')
            if data['code'] != 0:
                raise VideoLensError(f"Bilibili returned an error: {data['message']} ({data['code']})")
            return data['data']

        read_url(ydl, source.location)  # the API requires the device cookies set by the web page
        logged_in = any(cookie.name == 'SESSDATA' for cookie in ydl.cookiejar)
        identity = f'aid={video[2:]}' if video.startswith('av') else f'bvid={video}'
        aid = api(f'web-interface/view?{identity}')['aid']
        threads, total, page = {}, 0, 1
        while len(threads) < limit:
            data = api(f'v2/reply?type=1&oid={aid}&sort=1&pn={page}&ps={BILIBILI_PAGE}')
            uploader = data['upper']['mid']
            if page == 1:
                total = data['page']['acount']
                if data['upper'].get('top'):
                    top = data['upper']['top']
                    threads[top['rpid']] = _bilibili_thread(top, uploader, pinned=True)
            if not data['replies']:
                break
            for raw in data['replies']:
                threads.setdefault(raw['rpid'], _bilibili_thread(raw, uploader))
            page += 1
    note = None
    if not logged_in and total > len(threads):
        note = ('Without a login, Bilibili returns only a few top comments, so these do not represent the whole '
                'comment section. If more are needed, ask the user to set up login cookies as described in the README')
    return total, list(threads.values()), note


def _bilibili_thread(raw: dict, uploader: int, pinned: bool = False) -> dict:
    def convert(item, **extra):
        return _comment(item['member']['uname'], item['content']['message'], item['like'], item['ctime'],
                        item['mid'] == uploader, **extra)

    replies = [convert(item) for item in (raw.get('replies') or [])[:REPLIES_PER_COMMENT]]
    return {**convert(raw, pinned=pinned), 'reply_count': raw['rcount'], 'replies': replies}
