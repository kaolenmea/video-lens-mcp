"""Arrange the picture and speech in a form that is easy for AI to read."""
import re
from bisect import bisect_right

from .library import Video
from .sources import Segment
from .timecode import format_time

MAX_PAGE_CHARS = 8000
MAX_MATCHES = 20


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
    """Segments matching the most keywords come first, with one segment before and after for context."""
    words = keywords(query)
    starts = [visual.start for visual in video.visuals]
    matches = []
    for index, segment in enumerate(video.segments):
        count = count_matches(segment.text, words)
        if count:
            visual = video.visuals[bisect_right(starts, segment.start) - 1]
            matches.append((count, {
                'time': format_time(segment.start),
                'context': [_line(item) for item in video.segments[max(0, index - 1):index + 2]],
                'image_time': format_time(visual.time),
            }))
    matches.sort(key=lambda item: -item[0])
    return [match for _, match in matches[:MAX_MATCHES]]
