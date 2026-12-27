"""Picture analysis: find where the picture really changes, and extract frames by time."""
import io
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from .errors import VideoLensError
from .timecode import format_time

SAMPLE_SECONDS = 1.0
# Compare thumbnails in 16x9 blocks: this catches local changes such as new text on a slide while ignoring slight noise.
THUMBNAIL = (160, 90)
BLOCK = 10
BLOCK_CHANGE = 12
CHANGE_RATIOS = (0.25, 0.35, 0.5, 0.65, 0.8)
MAX_VISUALS_PER_MINUTE = 6
JPEG_QUALITY = 80


@dataclass
class Visual:
    """A stretch where the picture barely changes; time is the moment that represents it best."""
    start: float
    end: float
    time: float


def video_info(path: Path) -> tuple[float, bool]:
    """Return (duration, whether it has audio); files without a video track are not supported."""
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise VideoLensError('The file has no video track')
            return (container.duration or 0) / av.time_base, bool(container.streams.audio)
    except av.error.InvalidDataError as error:
        raise VideoLensError(f'Not a recognizable video file: {path.name}') from error


def _sample(path: Path):
    """Take one grayscale thumbnail per second."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.codec_context.skip_frame = 'NONREF'
        due = 0.0
        for frame in container.decode(stream):
            if frame.time is None or frame.time < due:
                continue
            due = frame.time + SAMPLE_SECONDS
            gray = frame.reformat(width=THUMBNAIL[0], height=THUMBNAIL[1], format='gray').to_ndarray()
            yield frame.time, gray


def changed_ratio(first: np.ndarray, second: np.ndarray) -> float:
    rows, columns = THUMBNAIL[1] // BLOCK, THUMBNAIL[0] // BLOCK
    blocks = np.abs(first.astype(np.int16) - second).reshape(rows, BLOCK, columns, BLOCK).mean(axis=(1, 3))
    return float((blocks > BLOCK_CHANGE).mean())


@dataclass
class _Shot:
    start: float
    times: list[float]  # the representative frame is chosen from these samples

    def __len__(self) -> int:
        return len(self.times)


def _split(samples: list[tuple[float, np.ndarray]], threshold: float) -> list[_Shot]:
    shots, reference = [], None
    for time, image in samples:
        if reference is None or changed_ratio(reference, image) > threshold:
            shots.append(_Shot(time, []))
            reference = image
        shots[-1].times.append(time)
    return shots


def _merge_shortest(shots: list[_Shot]) -> None:
    index = min(range(len(shots)), key=lambda i: len(shots[i]))
    neighbours = [i for i in (index - 1, index + 1) if 0 <= i < len(shots)]
    first, second = sorted((index, min(neighbours, key=lambda i: len(shots[i]))))
    # After merging, the longer stretch still provides the representative frame.
    longer = max(shots[first], shots[second], key=len)
    shots[first:second + 1] = [_Shot(shots[first].start, longer.times)]


def find_visuals(path: Path, duration: float) -> list[Visual]:
    samples = list(_sample(path))
    if not samples:
        raise VideoLensError('The video has no decodable frames')
    budget = max(8, round(duration / 60 * MAX_VISUALS_PER_MINUTE))
    # Constantly moving videos split into many pieces: relax the threshold first, then merge the shortest ones if still over.
    for threshold in CHANGE_RATIOS:
        shots = _split(samples, threshold)
        if len(shots) <= budget:
            break
    # A stretch with a single sample is most likely a transition, so merge it too.
    while len(shots) > budget or (len(shots) > 1 and min(map(len, shots)) < 2):
        _merge_shortest(shots)
    starts = [0.0, *(shot.start for shot in shots[1:])]
    ends = [*starts[1:], max(duration, samples[-1][0])]
    # Use a frame near the end, when slides that build up are most complete, but avoid a possible transition in the last second.
    return [Visual(start, end, shot.times[-2] if len(shot) >= 3 else shot.times[0])
            for start, end, shot in zip(starts, ends, shots)]


def extract_frames(path: Path, times: list[float], max_side: int) -> list[bytes]:
    """Extract JPEGs at the given times, scaled down so the longest side is at most max_side."""
    images = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        for time in times:
            container.seek(int(time * av.time_base))
            picked = None
            for frame in container.decode(stream):
                if frame.time is None:
                    continue
                if picked is not None and frame.time > time + 0.001:
                    break
                picked = frame
            if picked is None or time - picked.time > 2 * SAMPLE_SECONDS:
                raise VideoLensError(f'No picture at {format_time(time)}')
            image = picked.to_image()
            if picked.rotation:
                image = image.rotate(picked.rotation, expand=True)
            image.thumbnail((max_side, max_side))
            output = io.BytesIO()
            image.save(output, 'JPEG', quality=JPEG_QUALITY)
            images.append(output.getvalue())
    return images
