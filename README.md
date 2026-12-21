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

Mac (Apple Silicon), with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
npm install
uv venv --managed-python --python 3.12 .venv
source .venv/bin/activate
python -c "import platform; print(platform.machine())"   # must print arm64
uv pip install -r scripts/requirements.txt
python scripts/setup.py
npm start
```

`--managed-python` makes uv use its own native Python. Without it, uv or `python3 -m venv` can pick an Intel (x86_64) Python, such as an Intel Homebrew in `/usr/local` carried over by Migration Assistant. That runs under Rosetta, pip can then only find PyTorch 2.2.2 (the last Intel macOS build), and `setup.py` fails with `AttributeError: module 'torch.serialization' has no attribute 'safe_globals'` ([rf-detr #1888](https://github.com/roboflow/rf-detr/issues/1888)). If the check prints `x86_64`, delete `.venv` and recreate it as shown.

`setup.py` downloads Roboflow's official weights, exports them to ONNX, and fetches COCO's annotations and 500 of its images. It skips anything that is already there, so it is safe to run again. `--skip-coco` sets up speed only.

`npm start` opens the page in your default browser. If that is not Chrome, run `BROWSER=chrome npm start` on Windows (Git Bash), or open the printed address in Chrome yourself.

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

## Results

Speed is the median time from a decoded 720x1280 photo to finished boxes. The reference column is the published base M3 MacBook Air (8-core GPU, headless Chrome 157) from [rf-detr #1024](https://github.com/roboflow/rf-detr/issues/1024). Every run below matched the published accuracy within 0.3 mAP.

| Machine | GPU | Browser | Model | Speed | Base M3 | 95th percentile | Model only | mAP@50:95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [MacBook Pro 16" M2 Max](results/2026-12-19-m2-max-38c-chrome159.json) | 38-core | Chrome 159 | Nano, FP16 | 20.8 ms | 39 ms | 24.1 ms | 19.2 ms | 51.99 |
| | | | Nano, FP32 | 21.5 ms | 52 ms | 23.0 ms | 19.9 ms | 52.13 |
| | | | Small, FP16 | 27.9 ms | 67 ms | 28.8 ms | 25.2 ms | 56.40 |
| | | | Small, FP32 | 35.5 ms | 93 ms | 37.7 ms | 32.7 ms | 56.52 |
| | | | Medium, FP16 | 33.9 ms | 85 ms | 36.7 ms | 30.5 ms | 58.42 |
| | | | Medium, FP32 | 44.4 ms | 120 ms | 47.0 ms | 41.0 ms | 58.44 |
| [ROG Flow X16](results/2026-12-21-rtx-4070-laptop-chrome159.json) | RTX 4070 Laptop | Chrome 159 | Nano, FP16 | 29.6 ms | 39 ms | 37.5 ms | 26.4 ms | 51.99 |
| | | | Nano, FP32 | 23.1 ms | 52 ms | 27.8 ms | 20.0 ms | 52.13 |
| | | | Small, FP16 | 34.2 ms | 67 ms | 40.0 ms | 28.8 ms | 56.50 |
| | | | Small, FP32 | 34.0 ms | 93 ms | 38.6 ms | 28.6 ms | 56.52 |
| | | | Medium, FP16 | 42.2 ms | 85 ms | 50.1 ms | 35.7 ms | 58.29 |
| | | | Medium, FP32 | 39.6 ms | 120 ms | 45.4 ms | 33.1 ms | 58.44 |

### Adding your results

1. Run the full test as described above and press **Download JSON**.
2. Save the file in `results/` as `<date>-<machine>-<browser>.json`, for example `2026-12-19-m2-max-38c-chrome159.json`.
3. Add a `hardware` block at the top with what the browser cannot see: the exact machine, GPU core count or GPU model, memory, OS, browser version, and whether it was plugged in. Leave the measured values as they are.
4. Add your rows to the table above, linking the machine name to your file, and open a pull request. Only results whose accuracy matches are accepted.

## Development

```sh
npm test
npm run typecheck
npm run build
```

## License

The code is Apache 2.0. The model weights and COCO images are downloaded by `setup.py`, keep their own licenses, and are not part of this repo.
