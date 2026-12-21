# browser-vision-bench

Measures how fast and how accurately vision models find people in the browser, on your own GPU.

| Page | Question | Stops at |
| --- | --- | --- |
| **Photo test** | How fast is the model itself? | Finished boxes or outlines |
| **Video test** | How long does it take in a real page, with the GPU free or busy? | The result on screen |
| **Live preview** | How does it feel on my own camera? | Nothing is scored or saved |

The photo test's RF-DETR box rows repeat the test posted on [rf-detr #1024](https://github.com/roboflow/rf-detr/issues/1024).

## Models

| Model | Finds | Runs on | License |
| --- | --- | --- | --- |
| RF-DETR Nano, Small, Medium | Boxes | ONNX Runtime, WebGPU | Apache 2.0 |
| RF-DETR Seg Nano, Seg Small | Outlines | ONNX Runtime, WebGPU | Apache 2.0 |
| Sparrow, Sparrow Seg | Boxes, outlines | ONNX Runtime, WebGPU | Apache 2.0 |
| YOLO26n, YOLO26n-seg | Boxes, outlines | ONNX Runtime, WebGPU | AGPL-3.0 or paid |
| MediaPipe Object Detector (EfficientDet-Lite0) | Boxes | MediaPipe, WebGL | Apache 2.0 |
| MediaPipe Selfie (landscape) | One outline for everyone | MediaPipe, WebGL | Apache 2.0 |

## Setup

You need Node 22 or newer, Python 3.10 to 3.13, a current version of Chrome, and about 7 GB of free disk space.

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

`setup.py` downloads the official weights, exports them to ONNX, fetches 500 COCO photos and cuts eight 10 second test videos out of DanceTrack and MOTS20. It reads only the frames it needs, not the full datasets. It skips anything that is already there, so it is safe to run again if a download fails.

`npm start` opens the page in your default browser. If that is not Chrome, run `BROWSER=chrome npm start` on Windows (Git Bash), or open the printed address in Chrome yourself.

YOLO26 is optional because of its license. To include it:

```sh
pip install -r scripts/requirements-yolo.txt
python scripts/setup.py --yolo
```

On a Mac, use `uv pip install` in place of `pip install`, here and under [Development](#development). A venv made by uv has no `pip` of its own, so plain `pip` can install into a different Python.

## Running it

1. Plug the laptop in, close other apps and keep the tab in front.
2. Press **Quick check** and look at **GPU used**. It should name the GPU you mean to test.
3. Press **Run** for the full test on the photo and video pages. The video test takes about half an hour with every model and GPU load picked.
4. Press **Save to results folder**, then see [Adding your results](#adding-your-results).

### Laptops with two GPUs

Windows can give Chrome the built-in Intel graphics. If **GPU used** does not say NVIDIA, open Settings > System > Display > Graphics, set Chrome to High performance, fully quit Chrome and start it again.

## Photo test

- **Speed:** the time from a decoded 720x1280 photo to finished boxes or outlines. Each result is the median of 3 fresh sessions, each with 20 warmup and 100 timed runs. Every session gets a new worker, so nothing carries over.
- **Model only:** the same runs, counting just the model call. MediaPipe resizes inside its own call, so its number includes that.
- **Accuracy:** COCO box mAP@50:95 on the 500 val2017 images RF-DETR's cookbooks use (seed 0). The RF-DETR box rows should match the published number on any machine, within 0.3 points. If they do not, something is wrong with the setup.
- **GPU used:** read from the device the model's runtime really opened, not from a separate request to the browser.

Differences from the published test: it ran in headless Chrome 157 with RF-DETR's development version, and this page runs in your normal Chrome with rfdetr 1.13.2.

## Video test

Clips play in real time. The model gets the newest frame whenever it is free, as with a camera, and skips the ones it missed. Each model runs again at every GPU load you pick.

| Column | Meaning |
| --- | --- |
| Could do | Results a second it can keep up with |
| Total lag | Frame reaching the page until its result is on screen |
| Real time | Share of the time the mask on screen was under 100 ms old |
| Jumps a minute | How often it went over 60 ms without an update, then skipped ahead |
| Frame to result | Resizing, model and decoding, inside the worker |
| Model only | The model call |
| Live score | What was on screen, against where people were at that moment ([streaming accuracy](https://arxiv.org/abs/2005.10420)) |
| Accuracy | The same score with unlimited time |
| People found | Share of people caught, with unlimited time |
| Load drew | Frames a second the GPU load managed, next to what it manages without a model |

### Real time and jumps

Total lag is measured when a result appears. After that the result keeps getting older until the next one replaces it, so **Real time** follows its age the whole time it is on screen.

Both limits can be changed on the page, even after a run, and the table updates without running again. On a slow clip, a jump needs a missed frame: at 14 frames a second, even a perfect model has 71 ms gaps.

100 ms is only a starting point. The live preview has an **Extra delay** slider for finding the point where you notice it yourself, and can set the limit from there.

### GPU load

Real pages rarely give a model the whole GPU. The load stands in for a game, 3D scene or video effect: a fractal drawn at 1080p, up to 60 times a second.

- **Light, Medium and Heavy** are 28, 64 and 120 steps per pixel. The work is the same on every machine and every screen, so results compare.
- **The time in brackets** is what one frame of it costs on this GPU with nothing else running. Measure your own page's graphics the same way to see which level it is closest to.
- **View** decides how the load is shown: not at all (Plain), on people, or behind them. It does not change how much the load draws.

### Scores

Boxes are scored on DanceTrack with COCO mAP for people. Outlines are scored on MOTS20 by how much one mask for everyone overlaps the correct one, because Selfie cannot tell people apart. The two scores are not comparable with each other.

**Which looks best?** replays each model's real results side by side, lag included, with the names hidden.

**My video** and **Camera** have no correct answers, so they only measure speed. Tick **Nobody is in it** for an empty room and the page counts what gets marked by mistake.

Limits:

- A page cannot see the moment light leaves the monitor. Lag stops at the start of the next screen update, and leaves out the camera's and monitor's own delay.
- Frames go through normal memory on their way to the model, which is how most apps do it. Keeping them on the GPU could be faster.
- MOTS20 shows people walking in daylight, not dancing in the dark. That is what the DanceTrack clips and your own videos are for.

## Results

Photo test, RF-DETR boxes. Speed is the median time from a decoded 720x1280 photo to finished boxes. The reference column is the published base M3 MacBook Air (8-core GPU, headless Chrome 157) from [rf-detr #1024](https://github.com/roboflow/rf-detr/issues/1024). Every run below matched the published accuracy within 0.3 mAP.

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

1. Run the full test as described above and press **Save to results folder**. It writes `results/<date>-<machine>-<browser>-<test>.json`, for example `2026-12-21-rog-flow-x16-chrome159-photo-test.json`. The video test runs one precision at a time, so its files end in `-video-test-fp16` or `-video-test-fp32`. Save each run before starting the next.
2. Photo test files from before the video test have no `-photo-test` ending. Both kinds are fine.
3. Add a `hardware` block at the top with what the browser cannot see: the exact machine, GPU core count or GPU model, memory, OS, browser version, and whether it was plugged in. Leave the measured values as they are.
4. Add your rows to the table above, linking the machine name to your file, and open a pull request. Only results whose accuracy matches are accepted.

## Live preview

Runs one model on your camera with the GPU load and an extra delay on sliders, and shows the lag, real time and jumps as they change. The load's picture goes on people or behind them, so a slow model shows up as an effect that trails behind you. The camera picture never leaves the machine.

## Development

```sh
npm test
npm run typecheck
npm run build
```

The Python scripts have their own tests:

```sh
pip install -r scripts/requirements-dev.txt
python -m pytest scripts
```

## License

The code is Apache 2.0. Model weights, photos and videos are downloaded by `setup.py`, keep their own licenses, and are not part of this repo. DanceTrack's and MOTS20's annotations are for scoring only, and MOTS20's are non-commercial.
