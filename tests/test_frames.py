import io

import pytest
from conftest import color, slide
from PIL import Image

from video_lens_mcp.errors import VideoLensError
from video_lens_mcp.frames import contact_sheet, extract_frames, find_visuals, video_info


def pixel(data, position=(320, 180)):
    return Image.open(io.BytesIO(data)).getpixel(position)


def test_static_scene_gives_a_single_image(make_video):
    path = make_video([(30, color('red'))])
    assert len(find_visuals(path, 30)) == 1


def test_each_scene_gives_one_image_with_its_time_range(make_video):
    path = make_video([(6, color('red')), (10, color('blue')), (4, color('lime'))])
    visuals = find_visuals(path, 20)
    assert [(round(v.start), round(v.end)) for v in visuals] == [(0, 6), (6, 16), (16, 20)]
    red, blue, green = (pixel(data) for data in extract_frames(path, [v.time for v in visuals], 1280))
    assert red[0] > 200 and blue[2] > 200 and green[1] > 200


def test_progressive_slide_is_shown_when_complete(make_video):
    path = make_video([(5, color('blue')), (3, slide(1)), (3, slide(2)), (6, slide(3)), (5, color('red'))])
    visuals = find_visuals(path, 22)
    assert len(visuals) == 3
    image = extract_frames(path, [visuals[1].time], 1280)[0]
    assert max(pixel(image, (200, 150))) < 60  # the third line is visible


def test_brief_transition_is_not_a_separate_image(make_video):
    path = make_video([(8, color('red')), (1, color('white')), (8, color('blue'))])
    colors = [pixel(data) for data in extract_frames(path, [v.time for v in find_visuals(path, 17)], 1280)]
    assert len(colors) == 2
    assert colors[0][0] > 200 and colors[0][2] < 80 and colors[1][2] > 200 and colors[1][0] < 80


def test_constantly_changing_video_stays_within_budget(make_video):
    names = ['red', 'blue', 'lime', 'white', 'black', 'yellow']
    path = make_video([(120, lambda index: color(names[index // 10 % len(names)]))])
    visuals = find_visuals(path, 120)
    assert 8 <= len(visuals) <= 12
    assert visuals[0].start == 0 and visuals[-1].end == 120
    assert all(a.end == b.start for a, b in zip(visuals, visuals[1:]))
    assert all(v.start <= v.time <= v.end for v in visuals)


def test_large_images_are_shrunk_and_time_after_end_is_an_error(make_video):
    path = make_video([(5, color('red'))])
    assert Image.open(io.BytesIO(extract_frames(path, [1], 320)[0])).size == (320, 180)
    with pytest.raises(VideoLensError, match='No picture at 00:30'):
        extract_frames(path, [30], 320)


def test_contact_sheet_shows_frames_in_reading_order(make_video):
    path = make_video([(1, color('red')), (1, color('blue')), (1, color('lime')), (1, color('white'))])
    data = contact_sheet(path, [0.5, 1.5, 2.5, 3.5], 640)
    assert Image.open(io.BytesIO(data)).size == (640, 360)
    red, blue, green, white = (pixel(data, position) for position in [(160, 100), (480, 100), (160, 280), (480, 280)])
    assert red[0] > 200 and red[2] < 80 and blue[2] > 200 and blue[0] < 80
    assert green[1] > 200 and green[0] < 80 and min(white) > 200


def test_non_video_file_is_reported(tmp_path):
    path = tmp_path / 'note.mp4'
    path.write_text('not a video', encoding='utf-8')
    with pytest.raises(VideoLensError, match='Not a recognizable'):
        video_info(path)
