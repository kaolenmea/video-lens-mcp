"""Arrange the picture and speech in a form that is easy for AI to read."""
import re
from bisect import bisect_right

from .library import Video
from .sources import Segment
from .timecode import format_time

MAX_PAGE_CHARS = 8000
MAX_MATCHES = 20
UNSPACED = re.compile(r'[\u3040-\u30ff\u3400-\u9fff]')


def _line(segment: Segment) -> str:
    return f'[{format_time(segment.start)}] {segment.text}'


def timeline_page(video: Video, start: float, end: float, max_images: int) -> tuple[list[dict], float | None]:
    """Return one page of the timeline and where the next page starts; each item is a visual and what was said during it."""
    page, size = [], 0
    for visual in video.visuals:
        if visual.end <= start or visual.start >= end:
            continue
        if len(page) == max_images or size >= MAX_PAGE_CHARS:
            return page, max(visual.start, start)
        lines = []
        for segment in video.segments:
            if not max(visual.start, start) <= segment.start < min(visual.end, end):
                continue
            if lines and size >= MAX_PAGE_CHARS:
                page.append({'visual': visual, 'lines': lines})
                return page, segment.start
            lines.append(_line(segment))
            size += len(lines[-1])
        page.append({'visual': visual, 'lines': lines})
    return page, None


def keywords(query: str) -> list[str]:
    return [word.casefold() for word in query.split()]


def count_matches(text: str, words: list[str]) -> int:
    text = re.sub(r'\s+', ' ', text).casefold()
    return sum(word in text for word in words)


def search_transcript(video: Video, query: str) -> list[dict]:
    """Passages matching the most keywords come first, with one segment before and after for context.

    Segments are short, so a keyword may continue into the next segment, and keywords may be spread over neighbours.
    """
    text, offsets = _joined_text(video.segments)
    hits: dict[int, int] = {}  # first segment of a hit -> last segment
    words_at: dict[int, set[str]] = {}  # first segment of a hit -> keywords found there
    for word in keywords(query):
        position = text.find(word)
        while position != -1:
            first = bisect_right(offsets, position) - 1
            last = bisect_right(offsets, position + len(word) - 1) - 1
            hits[first] = max(hits.get(first, last), last)
            words_at.setdefault(first, set()).add(word)
            position = text.find(word, position + 1)

    passages = []
    for first, last in hits.items():
        context = range(max(0, first - 1), min(len(video.segments), last + 2))
        found = set().union(*(words_at.get(index, ()) for index in context))
        passages.append((len(found), first, last, context))
    passages.sort(key=lambda item: (-item[0], item[1]))

    starts = [visual.start for visual in video.visuals]
    matches, shown = [], []
    for _, first, last, context in passages:
        # Neighbouring hits share their context, so do not return the same passage twice.
        if any(first in other and last in other for other in shown):
            continue
        shown.append(context)
        segment = video.segments[first]
        visual = video.visuals[bisect_right(starts, segment.start) - 1]
        matches.append({
            'time': format_time(segment.start),
            'context': [_line(video.segments[index]) for index in context],
            'image_time': format_time(visual.time),
        })
        if len(matches) == MAX_MATCHES:
            break
    return matches


def _joined_text(segments: list[Segment]) -> tuple[str, list[int]]:
    """Return the whole transcript as one searchable text, and where each segment starts in it."""
    text, offsets = '', []
    for segment in segments:
        part = re.sub(r'\s+', ' ', segment.text).casefold()
        # Chinese and Japanese are written without spaces, so a word there can be split between two segments.
        if text and not (UNSPACED.match(text[-1]) or UNSPACED.match(part)):
            text += ' '
        offsets.append(len(text))
        text += part
    return text, offsets
