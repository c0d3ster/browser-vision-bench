"""Cut the short test videos and their correct answers out of DanceTrack and MOTS20.

Both datasets are several GB, so this reads only the frames it needs straight out of the online zip files.
"""
import configparser
import io
import json
import socket
import struct
import subprocess
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DANCETRACK = 'https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/val.zip'
MOTS = 'https://motchallenge.net/data/MOTS.zip'
SECONDS = 10
MAX_HEIGHT = 720
# Correct outlines are stored at this width. Finer than any model here draws.
MASK_WIDTH = 480
STILL_EVERY = 5
MOTS_PERSON, MOTS_IGNORE = 2, 10


@dataclass(frozen=True)
class Clip:
    id: str
    label: str
    url: str
    folder: str
    start: int
    outlines: bool
    # Practice clips set each model's cutoff and are never scored.
    practice: bool = False


CLIPS = (
    Clip('dance-0005', 'Dim studio, 4 dancers', DANCETRACK, 'val/dancetrack0005', 100, outlines=False),
    Clip('dance-0018', 'Blue stage light, close up', DANCETRACK, 'val/dancetrack0018', 60, outlines=False),
    Clip('dance-0090', 'Dark stage, purple light', DANCETRACK, 'val/dancetrack0090', 60, outlines=False),
    Clip('dance-0019', 'Practice: stage show', DANCETRACK, 'val/dancetrack0019', 100, outlines=False, practice=True),
    Clip('crowd-02', 'Town square, people far away', MOTS, 'MOTS/train/MOTS20-02', 0, outlines=True),
    Clip('crowd-05', 'Street, moving camera', MOTS, 'MOTS/train/MOTS20-05', 0, outlines=True),
    Clip('crowd-09', 'Shopping street, close up', MOTS, 'MOTS/train/MOTS20-09', 0, outlines=True),
    Clip('crowd-11', 'Practice: shopping mall', MOTS, 'MOTS/train/MOTS20-11', 0, outlines=True, practice=True),
)


resolve = socket.getaddrinfo


def resolve_ipv4_first(*args, **kwargs) -> list[tuple]:
    """MOTS20's server lists an IPv6 address that never answers, and Python waits over 20 seconds for it on every request."""
    return sorted(resolve(*args, **kwargs), key=lambda info: info[0] != socket.AF_INET)


def fetch(url: str, start: int, end: int, tries: int = 5) -> tuple[bytes, int]:
    """Bytes start to end of an online file, and the file's full size."""
    headers = {'Range': f'bytes={start}-{end}', 'User-Agent': 'browser-vision-bench'}
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                if response.status != 206:
                    raise RuntimeError(f'{url} does not allow partial downloads')
                return response.read(), int(response.headers['Content-Range'].split('/')[1])
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2**attempt)
    raise AssertionError('unreachable')


class RemoteFile(io.RawIOBase):
    """A file on a web server, read in pieces."""

    def __init__(self, url: str) -> None:
        self.url, self.position = url, 0
        self.size = fetch(url, 0, 0)[1]

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        data, _ = fetch(self.url, self.position, min(self.size, self.position + len(buffer)) - 1)
        buffer[:len(data)] = data
        self.position += len(data)
        return len(data)


def read_member(url: str, member: zipfile.ZipInfo) -> bytes:
    """One file from an online zip, with its own request so many can run at once."""
    # A zip entry starts with a 30 byte header, its name and some extra fields.
    spare = 30 + len(member.filename.encode()) + 1024
    data, _ = fetch(url, member.header_offset, member.header_offset + spare + member.compress_size)
    name_length, extra_length = struct.unpack('<HH', data[26:30])
    start = 30 + name_length + extra_length
    body = data[start:start + member.compress_size]
    content = zlib.decompress(body, -15) if member.compress_type == zipfile.ZIP_DEFLATED else body
    if zlib.crc32(content) != member.CRC:
        raise RuntimeError(f'{member.filename} arrived damaged')
    return content


def to_runs(mask: np.ndarray) -> list[int]:
    """Row by row run lengths, starting with empty pixels."""
    flat = np.concatenate(([0], mask.reshape(-1).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(flat))
    ends = np.concatenate((edges, [] if mask.reshape(-1)[-1] else [mask.size])).astype(int)
    return np.diff(np.concatenate(([0], ends))).tolist()


def read_boxes(lines: list[str], scale: float) -> dict[int, list[dict]]:
    frames: dict[int, list[dict]] = {}
    for line in lines:
        values = line.split(',')
        frames.setdefault(int(values[0]), []).append({'box': [round(float(v) * scale, 1) for v in values[2:6]]})
    return frames


def read_outlines(lines: list[str], scale: float, grid: tuple[int, int], wanted: range) -> tuple[dict, dict]:
    from faster_coco_eval.core import mask as coco_mask

    people: dict[int, list[dict]] = {}
    ignored: dict[int, np.ndarray] = {}
    for line in lines:
        frame, _, kind, height, width, rle = line.split(' ', 5)
        if int(frame) not in wanted or int(kind) not in (MOTS_PERSON, MOTS_IGNORE):
            continue
        mask = coco_mask.decode({'size': [int(height), int(width)], 'counts': rle.strip().encode()})
        small = np.asarray(Image.fromarray(mask * 255).resize(grid, Image.Resampling.BOX)) >= 128
        if int(kind) == MOTS_IGNORE:
            ignored[int(frame)] = ignored.get(int(frame), np.zeros_like(small)) | small
            continue
        if not small.any():
            continue
        rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
        box = [columns[0], rows[0], columns[-1] + 1 - columns[0], rows[-1] + 1 - rows[0]]
        people.setdefault(int(frame), []).append({'box': [round(float(v) * scale, 1) for v in box], 'runs': to_runs(small)})
    return people, ignored


def prepare_clip(clip: Clip, archive: zipfile.ZipFile, out: Path) -> None:
    import imageio_ffmpeg

    info = configparser.ConfigParser()
    info.read_string(archive.read(f'{clip.folder}/seqinfo.ini').decode())
    info = info['Sequence']
    fps, source_width, source_height = int(info['framerate']), int(info['imwidth']), int(info['imheight'])
    scale = min(1, MAX_HEIGHT / source_height)
    width, height = (round(v * scale / 2) * 2 for v in (source_width, source_height))
    names = sorted(n for n in archive.namelist() if n.startswith(f'{clip.folder}/{info["imdir"]}/') and n.endswith('.jpg'))
    names = names[clip.start:clip.start + SECONDS * fps]
    wanted = range(clip.start + 1, clip.start + 1 + len(names))

    stills = out / 'stills' / clip.id
    stills.mkdir(parents=True, exist_ok=True)
    video = out / f'{clip.id}.mp4'
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
        '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-g', str(fps), '-bf', '0', '-pix_fmt', 'yuv420p',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(video),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    with ThreadPoolExecutor(12) as pool:
        frames = pool.map(lambda name: read_member(clip.url, archive.getinfo(name)), names)
        for index, frame in enumerate(frames):
            image = Image.open(io.BytesIO(frame)).convert('RGB').resize((width, height), Image.Resampling.LANCZOS)
            encoder.stdin.write(image.tobytes())
            if index % STILL_EVERY == 0:
                image.save(stills / f'{index}.jpg', quality=95)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f'Could not encode {clip.id}')

    lines = archive.read(f'{clip.folder}/gt/gt.txt').decode().splitlines()
    truth = {
        'id': clip.id, 'label': clip.label, 'outlines': clip.outlines, 'practice': clip.practice, 'fps': fps,
        'width': width, 'height': height, 'stills': list(range(0, len(names), STILL_EVERY)),
    }
    if clip.outlines:
        grid = (MASK_WIDTH, round(MASK_WIDTH * height / width))
        people, ignored = read_outlines(lines, width / source_width, grid, wanted)
        truth |= {'grid': grid, 'ignored': [to_runs(ignored[f]) if f in ignored else [] for f in wanted]}
    else:
        people = read_boxes(lines, width / source_width)
    truth['people'] = [people.get(f, []) for f in wanted]
    (out / f'{clip.id}.json').write_text(json.dumps(truth, separators=(',', ':')), encoding='utf-8')


def prepare_clips(out: Path) -> None:
    socket.getaddrinfo = resolve_ipv4_first
    out.mkdir(parents=True, exist_ok=True)
    archives: dict[str, zipfile.ZipFile] = {}
    for clip in CLIPS:
        # The answers file is written last, so a clip that has one is complete.
        if (out / f'{clip.id}.json').exists():
            print(f'{clip.id}: already prepared')
            continue
        print(f'{clip.id}: downloading')
        if clip.url not in archives:
            archives[clip.url] = zipfile.ZipFile(io.BufferedReader(RemoteFile(clip.url), 1 << 20))
        prepare_clip(clip, archives[clip.url], out)
    entries = [{'id': c.id, 'label': c.label, 'outlines': c.outlines, 'practice': c.practice} for c in CLIPS]
    (out / 'index.json').write_text(json.dumps(entries, indent=2), encoding='utf-8')
