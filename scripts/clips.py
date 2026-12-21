"""Cut the short test videos and their correct answers out of DanceTrack, MOTS20, DAVIS and FaceSeg.

The first three are up to several GB, so this reads only the frames it needs straight out of the online zip files.
"""
import configparser
import io
import json
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DANCETRACK = 'https://huggingface.co/datasets/noahcao/dancetrack/resolve/main/val.zip'
MOTS = 'https://motchallenge.net/data/MOTS.zip'
DAVIS = 'https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip'
FACESEG = 'https://data.mendeley.com/public-files/datasets/n7cb3f53g9/files'
SECONDS = 10
MAX_HEIGHT = 720
# Correct outlines are stored at this width. Finer than any model here draws.
MASK_WIDTH = 480
STILL_EVERY = 5
MOTS_PERSON, MOTS_IGNORE = 2, 10
# DAVIS does not list a frame rate. Its videos were released at 24.
DAVIS_FPS = 24
FACESEG_FPS, FACESEG_SIZE = 30, (640, 480)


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
    # One or two people filling the picture. Scored apart from the street clips.
    close_up: bool = False
    # FaceSeg keeps its correct outlines in a second video.
    truth_folder: str = ''


CLIPS = (
    Clip('dance-0005', 'Dim studio, 4 dancers', DANCETRACK, 'val/dancetrack0005', 100, outlines=False),
    Clip('dance-0018', 'Blue stage light, close up', DANCETRACK, 'val/dancetrack0018', 60, outlines=False),
    Clip('dance-0090', 'Dark stage, purple light', DANCETRACK, 'val/dancetrack0090', 60, outlines=False),
    Clip('dance-0019', 'Practice: stage show', DANCETRACK, 'val/dancetrack0019', 100, outlines=False, practice=True),
    Clip('crowd-02', 'Town square, people far away', MOTS, 'MOTS/train/MOTS20-02', 0, outlines=True),
    Clip('crowd-05', 'Street, moving camera', MOTS, 'MOTS/train/MOTS20-05', 0, outlines=True),
    Clip('crowd-09', 'Shopping street, close up', MOTS, 'MOTS/train/MOTS20-09', 0, outlines=True),
    Clip('crowd-11', 'Practice: shopping mall', MOTS, 'MOTS/train/MOTS20-11', 0, outlines=True, practice=True),
    # Before 14 seconds the correct outlines mark the sofa as a person.
    Clip('close-room', 'Webcam, one person in a living room', FACESEG, 'fcf7efac-07f9-468a-8ef1-02256fea7204', 14 * FACESEG_FPS, outlines=True, close_up=True, truth_folder='46d45ef5-07c8-4c49-a0e9-95c64d758ea3'),
    Clip('close-dark', 'Webcam, one person, lights off then on', FACESEG, 'b82c8310-c819-4e54-9a82-ac83a25a2629', 18 * FACESEG_FPS, outlines=True, close_up=True, truth_folder='7bf230ed-149b-4b21-80fa-178e41bf2e9f'),
    Clip('close-dancer', 'One breakdancer, whole body', DAVIS, 'breakdance-flare', 0, outlines=True, close_up=True),
    Clip('close-dj', 'Stage light, DJ and one more person', DAVIS, 'disc-jockey', 0, outlines=True, close_up=True),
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


def person_from_mask(mask: np.ndarray, grid: tuple[int, int]) -> list[dict]:
    """One entry for everyone in a full size mask, or none if nobody is there."""
    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(grid, Image.Resampling.BOX)) >= 128
    if not small.any():
        return []
    rows, columns = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    box = [columns[0], rows[0], columns[-1] + 1 - columns[0], rows[-1] + 1 - rows[0]]
    return [{'box': [float(v) for v in box], 'runs': to_runs(small)}]


def outline_grid(width: int, height: int) -> tuple[int, int]:
    return MASK_WIDTH, round(MASK_WIDTH * height / width)


def write_video(clip: Clip, frames: Iterable[Image.Image], size: tuple[int, int], fps: int, out: Path) -> None:
    import imageio_ffmpeg

    stills = out / 'stills' / clip.id
    stills.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{size[0]}x{size[1]}', '-r', str(fps), '-i', '-', '-vf', 'scale=out_color_matrix=bt709:out_range=tv',
        '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-g', str(fps), '-bf', '0', '-pix_fmt', 'yuv420p',
        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(out / f'{clip.id}.mp4'),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    for index, image in enumerate(frames):
        encoder.stdin.write(image.tobytes())
        if index % STILL_EVERY == 0:
            image.save(stills / f'{index}.jpg', quality=95)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError(f'Could not encode {clip.id}')


def write_truth(clip: Clip, people: list[list[dict]], size: tuple[int, int], fps: int, out: Path, extra: dict) -> None:
    truth = {
        'id': clip.id, 'label': clip.label, 'outlines': clip.outlines, 'practice': clip.practice, 'fps': fps,
        'width': size[0], 'height': size[1], 'stills': list(range(0, len(people), STILL_EVERY)),
    }
    (out / f'{clip.id}.json').write_text(json.dumps(truth | extra | {'people': people}, separators=(',', ':')), encoding='utf-8')


def prepare_tracked(clip: Clip, archive: zipfile.ZipFile, out: Path) -> None:
    """DanceTrack and MOTS20, which share a layout."""
    info = configparser.ConfigParser()
    info.read_string(archive.read(f'{clip.folder}/seqinfo.ini').decode())
    info = info['Sequence']
    fps, source_width, source_height = int(info['framerate']), int(info['imwidth']), int(info['imheight'])
    scale = min(1, MAX_HEIGHT / source_height)
    width, height = (round(v * scale / 2) * 2 for v in (source_width, source_height))
    names = sorted(n for n in archive.namelist() if n.startswith(f'{clip.folder}/{info["imdir"]}/') and n.endswith('.jpg'))
    names = names[clip.start:clip.start + SECONDS * fps]
    wanted = range(clip.start + 1, clip.start + 1 + len(names))

    with ThreadPoolExecutor(12) as pool:
        frames = pool.map(lambda name: read_member(clip.url, archive.getinfo(name)), names)
        images = (Image.open(io.BytesIO(frame)).convert('RGB').resize((width, height), Image.Resampling.LANCZOS) for frame in frames)
        write_video(clip, images, (width, height), fps, out)

    lines = archive.read(f'{clip.folder}/gt/gt.txt').decode().splitlines()
    extra = {}
    if clip.outlines:
        grid = outline_grid(width, height)
        people, ignored = read_outlines(lines, width / source_width, grid, wanted)
        extra = {'grid': grid, 'ignored': [to_runs(ignored[f]) if f in ignored else [] for f in wanted]}
    else:
        people = read_boxes(lines, width / source_width)
    write_truth(clip, [people.get(f, []) for f in wanted], (width, height), fps, out, extra)


def prepare_davis(clip: Clip, archive: zipfile.ZipFile, out: Path) -> None:
    def names(kind: str, ending: str) -> list[str]:
        found = sorted(n for n in archive.namelist() if n.startswith(f'DAVIS/{kind}/480p/{clip.folder}/') and n.endswith(ending))
        return found[clip.start:clip.start + SECONDS * DAVIS_FPS]

    with ThreadPoolExecutor(12) as pool:
        def read(kind: str, ending: str) -> list[Image.Image]:
            return [Image.open(io.BytesIO(data)) for data in pool.map(lambda name: read_member(clip.url, archive.getinfo(name)), names(kind, ending))]

        pictures, masks = read('JPEGImages', '.jpg'), read('Annotations', '.png')
    # The video format needs even sizes, and DAVIS has some odd widths. Cropping keeps the outlines exact.
    width, height = (v // 2 * 2 for v in pictures[0].size)
    corner = (0, 0, width, height)
    write_video(clip, (picture.convert('RGB').crop(corner) for picture in pictures), (width, height), DAVIS_FPS, out)
    grid = outline_grid(width, height)
    people = [person_from_mask(np.asarray(mask.crop(corner)) > 0, grid) for mask in masks]
    write_truth(clip, people, (width, height), DAVIS_FPS, out, {'grid': grid})


def download_avi(url: str, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'browser-vision-bench'}), timeout=60) as response:
                data = response.read()
            # The server sometimes answers with an error message and a success code.
            if data.startswith(b'RIFF'):
                return data
        except OSError:
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f'{url} did not return a video')


def read_avi(url: str, start: int) -> np.ndarray:
    import imageio_ffmpeg

    width, height = FACESEG_SIZE
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'clip.avi'
        path.write_bytes(download_avi(url))
        # Picking frames by number keeps the picture and its outline on the same frame.
        pick = f'trim=start_frame={start}:end_frame={start + SECONDS * FACESEG_FPS},setpts=PTS-STARTPTS'
        command = [imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-i', str(path), '-vf', pick, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
        raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def prepare_faceseg(clip: Clip, out: Path) -> None:
    pictures, masks = (read_avi(f'{clip.url}/{file}/file_downloaded', clip.start) for file in (clip.folder, clip.truth_folder))
    if len(pictures) != len(masks):
        raise RuntimeError(f'{clip.id} has {len(pictures)} frames but {len(masks)} outlines')
    write_video(clip, map(Image.fromarray, pictures), FACESEG_SIZE, FACESEG_FPS, out)
    grid = outline_grid(*FACESEG_SIZE)
    people = [person_from_mask(mask.mean(2) >= 128, grid) for mask in masks]
    write_truth(clip, people, FACESEG_SIZE, FACESEG_FPS, out, {'grid': grid})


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
        if clip.url == FACESEG:
            prepare_faceseg(clip, out)
            continue
        if clip.url not in archives:
            archives[clip.url] = zipfile.ZipFile(io.BufferedReader(RemoteFile(clip.url), 1 << 20))
        prepare = prepare_davis if clip.url == DAVIS else prepare_tracked
        prepare(clip, archives[clip.url], out)
    entries = [{'id': c.id, 'label': c.label, 'outlines': c.outlines, 'practice': c.practice, 'closeUp': c.close_up} for c in CLIPS]
    (out / 'index.json').write_text(json.dumps(entries, indent=2), encoding='utf-8')
