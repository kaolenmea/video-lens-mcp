"""Picture analysis: find where the picture really changes, and extract frames by time."""
import io
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .errors import VideoLensError
from .timecode import format_precise_time, format_time

SAMPLE_SECONDS = 1.0
# Compare thumbnails in 16x9 blocks: this catches local changes such as new text on a slide while ignoring slight noise.
THUMBNAIL = (160, 90)
BLOCK = 10
BLOCK_CHANGE = 12
CHANGE_RATIOS = (0.25, 0.35, 0.5, 0.65, 0.8)
MAX_VISUALS_PER_MINUTE = 6
JPEG_QUALITY = 80
LABEL_SIZE = 20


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
            image = _to_image(next(_frames_at(container, [time])))
            image.thumbnail((max_side, max_side))
            images.append(_jpeg(image))
    return images


def contact_sheet(path: Path, times: list[float], max_side: int) -> bytes:
    """Put the frames at the given increasing times into one grid, in reading order and labelled with their times."""
    with av.open(str(path)) as container:
        container.streams.video[0].thread_type = 'AUTO'
        images = []
        for frame in _frames_at(container, times):
            image = _to_image(frame)
            if not images:
                columns, size = _grid(len(times), image.size, max_side)
            images.append(image.resize(size))
    width, height = size
    sheet = Image.new('RGB', (columns * width, -(-len(images) // columns) * height))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=LABEL_SIZE)
    for index, (time, image) in enumerate(zip(times, images)):
        corner = (index % columns * width, index // columns * height)
        sheet.paste(image, corner)
        label = format_precise_time(time)
        draw.rectangle(draw.textbbox(corner, label, font=font), fill='black')
        draw.text(corner, label, font=font, fill='white')
    return _jpeg(sheet)


def _grid(count: int, size: tuple[int, int], max_side: int) -> tuple[int, tuple[int, int]]:
    """Return the number of columns that makes the pictures largest, and the size of each picture."""
    def scale(columns: int) -> float:
        rows = -(-count // columns)
        return min(1, max_side / (columns * size[0]), max_side / (rows * size[1]))

    columns = max(range(1, count + 1), key=scale)
    return columns, (int(size[0] * scale(columns)), int(size[1] * scale(columns)))


def _frames_at(container, times: list[float]):
    """Yield the frame on screen at each of the given increasing times, decoding the stretch only once."""
    container.seek(int(times[0] * av.time_base))
    remaining = list(times)
    shown = None
    for frame in container.decode(container.streams.video[0]):
        if frame.time is None:
            continue
        while shown is not None and frame.time > remaining[0] + 0.001:
            yield shown
            remaining.pop(0)
            if not remaining:
                return
        shown = frame
    for time in remaining:
        if shown is None or time - shown.time > 2 * SAMPLE_SECONDS:
            raise VideoLensError(f'No picture at {format_time(time)}')
        yield shown


def _to_image(frame) -> Image.Image:
    image = frame.to_image()
    return image.rotate(frame.rotation, expand=True) if frame.rotation else image


def _jpeg(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, 'JPEG', quality=JPEG_QUALITY)
    return output.getvalue()
