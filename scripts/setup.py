"""Prepare the models and data for the benchmark page.

  python scripts/setup.py                 # everything
  python scripts/setup.py --models nano   # one model
  python scripts/setup.py --skip-coco     # speed only, no accuracy data

Writes to public/models and public/data, which git ignores.
"""
import argparse
import json
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / 'public' / 'models'
DATA_DIR = ROOT / 'public' / 'data'
CACHE_DIR = ROOT / '.cache'
SAMPLE_URL = 'https://media.roboflow.com/notebooks/examples/dog.jpeg'
MODEL_CLASSES = {'nano': 'RFDETRNano', 'small': 'RFDETRSmall', 'medium': 'RFDETRMedium'}


def export_model(name: str) -> None:
    """Export one model to FP32 and FP16 ONNX, unless both files exist."""
    targets = {precision: MODELS_DIR / f'{name}-{precision}.onnx' for precision in ('fp32', 'fp16')}
    if all(path.exists() for path in targets.values()):
        print(f'{name}: already exported')
        return
    import rfdetr
    # Private helper, and the only FP16 route in rfdetr 1.13.2. See rf-detr issue #1024.
    from rfdetr.export._tensorrt.exporter import _cast_onnx_to_fp16

    work = CACHE_DIR / f'export-{name}'
    shutil.rmtree(work, ignore_errors=True)
    # verbose=False keeps this machine's file paths out of the exported graph.
    getattr(rfdetr, MODEL_CLASSES[name])().export(format='onnx', output_dir=str(work), verbose=False)
    source = next(work.glob('*.onnx'))
    fp16 = _cast_onnx_to_fp16(str(source))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(fp16, targets['fp16'])
    shutil.move(str(source), targets['fp32'])
    shutil.rmtree(work)
    print(f'{name}: exported')


def prepare_coco() -> None:
    """Copy the 500 COCO images RF-DETR's cookbooks score (seed 0), with their boxes in one small file."""
    out = DATA_DIR / 'coco500'
    if (out / 'truth.json').exists():
        print('coco500: already prepared')
        return
    from rfdetr.export._benchmark import fetch_coco_val2017

    print('coco500: downloading COCO annotations (about 240 MB) and 500 images')
    subset = fetch_coco_val2017(CACHE_DIR / 'coco', n_images=500, seed=0)
    annotations = json.loads(subset.annotations_path.read_text(encoding='utf-8'))
    ids = set(subset.image_ids)
    images = [image for image in annotations['images'] if image['id'] in ids]
    (out / 'images').mkdir(parents=True, exist_ok=True)
    for image in images:
        shutil.copy(subset.images_dir / image['file_name'], out / 'images' / image['file_name'])
    truth = {
        'images': [{'id': image['id'], 'file': image['file_name']} for image in images],
        'truths': [
            {'imageId': a['image_id'], 'classId': a['category_id'], 'box': a['bbox'], 'crowd': bool(a['iscrowd'])}
            for a in annotations['annotations']
            if a['image_id'] in ids
        ],
    }
    (out / 'truth.json').write_text(json.dumps(truth), encoding='utf-8')
    print(f'coco500: {len(images)} images ready')


def prepare_sample() -> None:
    """Download the 720x1280 photo used for timing."""
    target = DATA_DIR / 'sample.jpg'
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(SAMPLE_URL, headers={'User-Agent': 'browser-vision-bench'})
    with urllib.request.urlopen(request) as response:
        target.write_bytes(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', choices=list(MODEL_CLASSES), default=list(MODEL_CLASSES))
    parser.add_argument('--skip-coco', action='store_true')
    args = parser.parse_args()
    prepare_sample()
    for name in args.models:
        export_model(name)
    if not args.skip_coco:
        prepare_coco()
    print('Done. Run: npm start')


if __name__ == '__main__':
    main()
