"""Run with: python -m pytest scripts"""
import sys
import types
from pathlib import Path

import pytest
import setup


@pytest.fixture
def fake_coco(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """COCO with ids 1 to 700: the scored draw takes the first 500, the second draw a mix that overlaps it."""
    images = tmp_path / 'val2017'
    images.mkdir()
    for image_id in range(1, 701):
        (images / f'{image_id:012d}.jpg').write_bytes(b'jpg')

    def fetch(root: Path, n_images: int, seed: int) -> types.SimpleNamespace:
        ids = list(range(1, 501)) if seed == setup.COCO_SEED else list(range(250, 250 + n_images))
        return types.SimpleNamespace(images_dir=images, image_ids=tuple(ids))

    benchmark = types.ModuleType('rfdetr.export._benchmark')
    benchmark.fetch_coco_val2017 = fetch
    monkeypatch.setitem(sys.modules, 'rfdetr.export._benchmark', benchmark)
    monkeypatch.setattr(setup, 'CACHE_DIR', tmp_path / 'cache')
    return tmp_path


def calibration_ids(folder: Path) -> set[int]:
    return {int(path.stem) for path in folder.glob('*.jpg')}


def test_calibration_images_are_never_scored(fake_coco: Path) -> None:
    ids = calibration_ids(setup.prepare_calibration())
    assert len(ids) == setup.N_CALIB
    assert ids.isdisjoint(range(1, 501))


def test_stray_files_are_cleared(fake_coco: Path) -> None:
    stale = setup.CACHE_DIR / 'calibration'
    stale.mkdir(parents=True)
    (stale / '000000000001.jpg').write_bytes(b'scored image')
    assert 1 not in calibration_ids(setup.prepare_calibration())
