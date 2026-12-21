"""Prepare the models and data for the benchmark page.

  python scripts/setup.py                 # everything
  python scripts/setup.py --models nano   # one model
  python scripts/setup.py --skip-coco     # no 500 image accuracy data
  python scripts/setup.py --skip-clips    # no test videos
  python scripts/setup.py --yolo          # add YOLO26, after: pip install -r scripts/requirements-yolo.txt

Writes to public/models and public/data, which git ignores.
"""
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / 'public' / 'models'
DATA_DIR = ROOT / 'public' / 'data'
CACHE_DIR = ROOT / '.cache'
SAMPLE_URL = 'https://media.roboflow.com/notebooks/examples/dog.jpeg'
RFDETR_CLASSES = {
    'nano': 'RFDETRNano',
    'small': 'RFDETRSmall',
    'medium': 'RFDETRMedium',
    'seg-nano': 'RFDETRSegNano',
    'seg-small': 'RFDETRSegSmall',
}
SPARROW_MODELS = ('sparrow', 'sparrow-seg')
YOLO_MODELS = ('yolo26n', 'yolo26n-seg')
MEDIAPIPE = 'https://storage.googleapis.com/mediapipe-models'
MEDIAPIPE_MODELS = {
    'efficientdet': f'{MEDIAPIPE}/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite',
    'selfie': f'{MEDIAPIPE}/image_segmenter/selfie_segmenter_landscape/float16/1/selfie_segmenter_landscape.tflite',
}
ALL_MODELS = (*RFDETR_CLASSES, *SPARROW_MODELS, *YOLO_MODELS, *MEDIAPIPE_MODELS)


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'browser-vision-bench'})
    with urllib.request.urlopen(request) as response:
        target.write_bytes(response.read())


def export_source(name: str, work: Path, half: bool = False) -> Path:
    """Export one model to ONNX with its own library. Only Sparrow's library also exports FP16."""
    if name in RFDETR_CLASSES:
        import rfdetr

        # verbose=False keeps this machine's file paths out of the exported graph.
        getattr(rfdetr, RFDETR_CLASSES[name])().export(format='onnx', output_dir=str(work), verbose=False)
        return next(work.glob('*.onnx'))
    # Sparrow exports twice into the same folder, once for each precision.
    work.mkdir(parents=True, exist_ok=True)
    if name in SPARROW_MODELS:
        from sparrow import Sparrow

        output = work / f'{name}-{"fp16" if half else "fp32"}.onnx'
        return Path(Sparrow('sparrow').export(format='onnx', output=output, imgsz=640, masks=name == 'sparrow-seg', half=half))
    from ultralytics import YOLO

    # nms=False picks YOLO26's own head that needs no cleanup step for repeated boxes.
    return Path(YOLO(work / f'{name}.pt').export(format='onnx', imgsz=640, opset=17, nms=False))


def save_fp16(source: Path, target: Path) -> None:
    """Write an FP16 copy that still takes and returns FP32."""
    import onnx
    from onnxruntime.transformers import float16

    onnx.save(float16.convert_float_to_float16(onnx.load(source), keep_io_types=True), target)


def export_model(name: str) -> None:
    """Put one model in public/models: FP32 and FP16 ONNX, or MediaPipe's own file. Skips what exists."""
    if name in MEDIAPIPE_MODELS:
        target = MODELS_DIR / f'{name}.tflite'
        if not target.exists():
            download(MEDIAPIPE_MODELS[name], target)
        print(f'{name}: ready')
        return
    targets = {precision: MODELS_DIR / f'{name}-{precision}.onnx' for precision in ('fp32', 'fp16')}
    if all(path.exists() for path in targets.values()):
        print(f'{name}: already exported')
        return
    work = CACHE_DIR / f'export-{name}'
    shutil.rmtree(work, ignore_errors=True)
    source = export_source(name, work)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if name in SPARROW_MODELS:
        # Sparrow's own FP16 export keeps its large averages in FP32. Converted afterwards, they overflow on a GPU.
        shutil.move(str(export_source(name, work, half=True)), targets['fp16'])
    else:
        save_fp16(source, targets['fp16'])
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
    download(SAMPLE_URL, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', choices=ALL_MODELS)
    parser.add_argument('--yolo', action='store_true', help='add YOLO26 (AGPL-3.0 or paid)')
    parser.add_argument('--skip-coco', action='store_true')
    parser.add_argument('--skip-clips', action='store_true')
    args = parser.parse_args()
    names = args.models or [name for name in ALL_MODELS if args.yolo or name not in YOLO_MODELS]
    prepare_sample()
    for name in names:
        export_model(name)
    if not args.skip_coco:
        prepare_coco()
    if not args.skip_clips:
        sys.path.insert(0, str(Path(__file__).parent))
        from clips import prepare_clips

        prepare_clips(DATA_DIR / 'clips')
    print('Done. Run: npm start')


if __name__ == '__main__':
    main()
