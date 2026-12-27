import av
import pytest
from PIL import Image, ImageDraw

from video_lens_mcp import config, server
from video_lens_mcp.library import Library


@pytest.fixture(autouse=True)
def library(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'CACHE_DIR', tmp_path / 'cache')
    library = Library()
    monkeypatch.setattr(server, 'library', library)
    return library


@pytest.fixture
def make_video(tmp_path):
    """Make a silent 5 fps video from [(seconds, picture)]; a picture is an image or a function of the frame index."""
    def make(scenes, name='video.mp4'):
        path = tmp_path / name
        with av.open(str(path), 'w') as container:
            stream = container.add_stream('mpeg4', rate=5)
            stream.width, stream.height, stream.pix_fmt = 640, 360, 'yuv420p'
            stream.bit_rate = 2_000_000
            for seconds, scene in scenes:
                for index in range(seconds * 5):
                    image = scene(index) if callable(scene) else scene
                    container.mux(stream.encode(av.VideoFrame.from_image(image)))
            container.mux(stream.encode())
        return path
    return make


def color(name):
    return Image.new('RGB', (640, 360), name)


def slide(lines):
    """A white slide with the given number of text lines, to simulate content that builds up."""
    image = color('white')
    draw = ImageDraw.Draw(image)
    for index in range(lines):
        draw.rectangle((40, 40 + index * 50, 400, 60 + index * 50), fill='black')
    return image
