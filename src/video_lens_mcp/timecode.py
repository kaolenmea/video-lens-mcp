import math

from .errors import VideoLensError


def format_time(seconds: float) -> str:
    minutes, second = divmod(int(seconds), 60)
    hour, minute = divmod(minutes, 60)
    return f'{hour}:{minute:02d}:{second:02d}' if hour else f'{minute:02d}:{second:02d}'


def format_precise_time(seconds: float) -> str:
    """Like format_time, but with hundredths of a second."""
    whole, hundredths = divmod(round(seconds * 100), 100)
    return f'{format_time(whole)}.{hundredths:02d}'


def parse_time(value: str) -> float:
    """Parse seconds, mm:ss or hh:mm:ss."""
    try:
        numbers = [float(part) for part in value.strip().split(':')]
    except ValueError:
        numbers = []
    if not 1 <= len(numbers) <= 3 or any(number < 0 or not math.isfinite(number) for number in numbers):
        raise VideoLensError(f'Invalid time: {value!r}; use seconds, mm:ss or hh:mm:ss')
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60 + number
    return seconds
