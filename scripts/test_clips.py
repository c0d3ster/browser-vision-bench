"""Run with: python -m pytest scripts"""
import io
import zipfile

import clips
import numpy as np
import pytest
from faster_coco_eval.core import mask as coco_mask


def fill(runs: list[int], size: int) -> np.ndarray:
    """Turn run lengths back into pixels, the way the page does."""
    flat = np.zeros(size, dtype=bool)
    position = 0
    for index, length in enumerate(runs):
        if index % 2 == 1:
            flat[position:position + length] = True
        position += length
    return flat


def mots_line(frame: int, kind: int, mask: np.ndarray) -> str:
    rle = coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))['counts'].decode()
    return f'{frame} 1001 {kind} {mask.shape[0]} {mask.shape[1]} {rle}'


def square(top: int, left: int) -> np.ndarray:
    """An 8x8 picture with one 4x4 square filled in."""
    mask = np.zeros((8, 8), dtype=bool)
    mask[top:top + 4, left:left + 4] = True
    return mask


@pytest.mark.parametrize('pixels', [
    [0, 0, 0, 0],
    [1, 1, 1, 1],
    [1, 0, 0, 1],
    [0, 1, 1, 0],
])
def test_runs_keep_every_pixel(pixels):
    mask = np.array(pixels, dtype=bool).reshape(2, 2)
    runs = clips.to_runs(mask)
    assert fill(runs, mask.size).tolist() == mask.reshape(-1).tolist()


def test_boxes_are_grouped_by_frame_and_scaled():
    frames = clips.read_boxes(['1,7,100,200,50,80,1,1,1', '3,7,10,20,30,40,1,1,1'], scale=0.5)
    assert frames == {1: [{'box': [50.0, 100.0, 25.0, 40.0]}], 3: [{'box': [5.0, 10.0, 15.0, 20.0]}]}


def test_outlines_are_scaled_to_the_grid():
    people, ignored = clips.read_outlines([mots_line(1, clips.MOTS_PERSON, square(0, 4))], 0.5, (4, 4), range(1, 2))
    assert people[1][0]['box'] == [2.0, 0.0, 2.0, 2.0]
    assert fill(people[1][0]['runs'], 16).reshape(4, 4).tolist() == square(0, 4)[::2, ::2].tolist()
    assert ignored == {}


def test_outlines_skip_other_frames_and_cars():
    car = 1
    lines = [mots_line(9, clips.MOTS_PERSON, square(0, 0)), mots_line(1, car, square(0, 0))]
    assert clips.read_outlines(lines, 1, (8, 8), range(1, 5)) == ({}, {})


def test_unlabeled_groups_are_kept_apart():
    people, ignored = clips.read_outlines([mots_line(1, clips.MOTS_IGNORE, square(4, 4))], 1, (8, 8), range(1, 2))
    assert people == {}
    assert ignored[1].tolist() == square(4, 4).tolist()


def test_a_mask_becomes_one_person():
    person, = clips.person_from_mask(square(0, 4), (4, 4))
    assert person['box'] == [4.0, 0.0, 4.0, 4.0]
    assert fill(person['runs'], 16).reshape(4, 4).tolist() == square(0, 4)[::2, ::2].tolist()


def test_an_empty_mask_has_nobody():
    assert clips.person_from_mask(np.zeros((8, 8), dtype=bool), (4, 4)) == []


@pytest.fixture
def online_zip(monkeypatch):
    """A small zip in memory that answers like the web server does."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('packed.txt', b'hello ' * 100, zipfile.ZIP_DEFLATED)
        archive.writestr('plain.txt', b'not packed', zipfile.ZIP_STORED)
    data = bytearray(buffer.getvalue())
    monkeypatch.setattr(clips, 'fetch', lambda url, start, end: (bytes(data[start:end + 1]), len(data)))
    return data


def test_reads_single_files_out_of_an_online_zip(online_zip):
    archive = zipfile.ZipFile(io.BufferedReader(clips.RemoteFile('https://example.com/a.zip')))
    assert clips.read_member('', archive.getinfo('packed.txt')) == b'hello ' * 100
    assert clips.read_member('', archive.getinfo('plain.txt')) == b'not packed'


def test_notices_a_damaged_download(online_zip):
    member = zipfile.ZipFile(io.BytesIO(bytes(online_zip))).getinfo('plain.txt')
    online_zip[online_zip.index(b'not packed')] ^= 1
    with pytest.raises(RuntimeError, match='damaged'):
        clips.read_member('', member)


def test_tries_again_after_a_dropped_connection(monkeypatch):
    calls = []

    class Response(io.BytesIO):
        status = 206
        headers = {'Content-Range': 'bytes 0-1/50'}

    def urlopen(request, timeout):
        calls.append(request)
        if len(calls) == 1:
            raise ConnectionResetError
        return Response(b'ok')

    monkeypatch.setattr(clips.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(clips.time, 'sleep', lambda seconds: None)
    assert clips.fetch('https://example.com/a.zip', 0, 1) == (b'ok', 50)
    assert len(calls) == 2


def test_every_kind_of_clip_has_one_for_practice():
    for outlines in (True, False):
        assert sum(clip.practice for clip in clips.CLIPS if clip.outlines == outlines) == 1
