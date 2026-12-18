# browser-vision-bench

Measures the speed and accuracy of vision models in the browser, on your own GPU.

Step 1 repeats the RF-DETR box test posted on [rf-detr #1024](https://github.com/roboflow/rf-detr/issues/1024): Nano, Small and Medium on WebGPU, FP16 and FP32.

## Setup

You need Node 22 or newer, Python 3.10 to 3.13, a current version of Chrome, and about 5 GB of free disk space.

Windows (Git Bash):

```sh
npm install
py -m venv .venv
source .venv/Scripts/activate
pip install -r scripts/requirements.txt
python scripts/setup.py
npm start
```

Mac:

```sh
npm install
python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/requirements.txt
python scripts/setup.py
npm start
```

`setup.py` downloads Roboflow's official weights, exports them to ONNX, and fetches COCO's annotations and 500 of its images. It skips anything that is already there, so it is safe to run again. `--skip-coco` sets up speed only.

## Running it

1. Plug the laptop in, close other apps and keep the tab in front.
2. Press **Quick check** and look at **GPU used**. It should name the GPU you mean to test.
3. Press **Run** for the full test.
4. Press **Copy as Markdown** or **Download JSON**.

### Laptops with two GPUs

Windows can give Chrome the built-in Intel graphics. If **GPU used** does not say NVIDIA, open Settings > System > Display > Graphics, set Chrome to High performance, fully quit Chrome and start it again.

## What is measured

- **Speed:** the time from a decoded 720x1280 photo to finished boxes. That covers resizing, the model and decoding. Each result is the median of 3 fresh sessions, each with 20 warmup and 100 timed runs. Every session gets a new worker, so nothing carries over.
- **Accuracy:** COCO box mAP@50:95 on the 500 val2017 images RF-DETR's cookbooks use (seed 0). It should match the published number on any machine, within 0.3 points. If it does not, something is wrong with the setup.
- **GPU used:** read from the device ONNX Runtime really opened, not from a separate request to the browser.

Differences from the published test: it ran in headless Chrome 157 with RF-DETR's development version, and this page runs in your normal Chrome with rfdetr 1.13.2.

## Development

```sh
npm test
npm run typecheck
npm run build
```

## License

The code is Apache 2.0. The model weights and COCO images are downloaded by `setup.py`, keep their own licenses, and are not part of this repo.
