# browser-vision-bench

Measures how fast and how accurately vision models find people in the browser, on your own GPU.

| Page | Question | Stops at |
| --- | --- | --- |
| **Photo test** | How fast is the model itself? | Finished boxes or outlines |
| **Video test** | How long does it take in a real page, with the GPU free or busy? | The result on screen |
| **Live preview** | How does it feel on my own camera? | Nothing is scored, only your blind test answers can be saved |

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

`setup.py` downloads the official weights, exports them to ONNX, fetches 500 COCO photos and cuts twelve short test videos out of DanceTrack, MOTS20, DAVIS and FaceSeg. It reads only the frames it needs, not the full datasets. It skips anything that is already there, so it is safe to run again if a download fails.

`npm start` opens the page in your default browser. If that is not Chrome, run `BROWSER=chrome npm start` on Windows (Git Bash), or open the printed address in Chrome yourself.

YOLO26 is optional because of its license. To include it:

```sh
pip install -r scripts/requirements-yolo.txt
python scripts/setup.py --yolo
```

RF-DETR's own INT8 export is optional too, because each model takes a few minutes to calibrate:

```sh
python scripts/setup.py --int8
```

It calibrates on 100 COCO images, held apart from the 500 that are scored, the same way RF-DETR's CPU cookbook does. Tick **INT8** under Precision on the photo test, or pick it on the other pages. Only the RF-DETR models have it.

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
- **View** decides how the load is shown: not at all (Plain), on people, or behind them. On people covers them at 50% so they show through, and the live preview has a slider for it. It does not change how much the load draws.

### Scores

Boxes are scored on DanceTrack with COCO mAP for people. Outlines are scored on MOTS20 by how much one mask for everyone overlaps the correct one, because Selfie cannot tell people apart. The two scores are not comparable with each other.

Pick **Close up clips** under Video to score outlines on one or two people filling the picture, as on a stream. Those scores are kept apart from the street ones.

**Which looks best?** replays each model's real results side by side, lag included, with the names hidden.

**My video** and **Camera** have no correct answers, so they only measure speed. Tick **Nobody is in it** for an empty room and the page counts what gets marked by mistake.

Limits:

- A page cannot see the moment light leaves the monitor. Lag stops at the start of the next screen update, and leaves out the camera's and monitor's own delay.
- Frames go through normal memory on their way to the model, which is how most apps do it. Keeping them on the GPU could be faster.
- The close up clips are few: two 10 second webcam clips of the same person, who barely moves, and two 3 second DAVIS clips. One of those has two people in it. Every model but RF-DETR Seg Nano keeps the cutoff found on a street clip.
- RF-DETR Seg Nano's cutoff is now 0.3. The full video test results below used 0.55, so they are not comparable with [the runs at 0.3](#close-up-clips-and-the-03-cutoff). The live preview has a slider to try others.
- MOTS20 shows people walking in daylight, not dancing in the dark. That is what the DanceTrack clips and your own videos are for.

## Results

### What stands out

- **A busy GPU changes the winner.** In FP16, the M2 Max has less lag on 9 of 11 models with the GPU free, and the RTX 4070 laptop has less on all 11 under Heavy load. Test with your own page's graphics running.
- **The faster precision depends on the machine.** FP16 is faster for every RF-DETR model on the M2 Max. On the RTX 4070 laptop, FP32 is faster in the photo test, and the two are close in the video test.
- **FP16 costs almost no accuracy:** within 0.4 points of FP32 for every model, on both machines.
- **The lowest lag is not the best mask.** MediaPipe Selfie has the lowest lag, but scores 53 to 54 for accuracy where the other outline models score 80 to 83.
- **The screen's refresh rate is part of the lag.** Going from 60 to 120 Hz cut the laptop's lag by 8 to 25 ms on most models.

### Photo test, RF-DETR boxes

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

### Photo test, every model

Speed is the median, measured the same way as above. Selfie finds no boxes, so it has no mAP. MediaPipe models come in one precision.

| Model | [MacBook Pro 16" M2 Max](results/2026-12-20-macbook-pro-16-m2-max-chrome159-photo-test.json) | [ROG Flow X16, RTX 4070 Laptop](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-chrome159-photo-test.json) | mAP@50:95, Mac | mAP@50:95, ROG |
| --- | --- | --- | --- | --- |
| RF-DETR Nano, FP16 | 20.7 ms | 30.5 ms | 51.99 | 51.99 |
| RF-DETR Nano, FP32 | 22.1 ms | 25.6 ms | 52.13 | 52.13 |
| RF-DETR Small, FP16 | 28.7 ms | 37.4 ms | 56.40 | 56.50 |
| RF-DETR Small, FP32 | 36.7 ms | 36.1 ms | 56.52 | 56.52 |
| RF-DETR Medium, FP16 | 34.0 ms | 45.4 ms | 58.42 | 58.29 |
| RF-DETR Medium, FP32 | 45.9 ms | 41.7 ms | 58.44 | 58.44 |
| YOLO26n, FP16 | 19.4 ms | 28.9 ms | 44.99 | 45.08 |
| YOLO26n, FP32 | 22.2 ms | 30.1 ms | 45.14 | 45.14 |
| Sparrow, FP16 | 44.9 ms | 97.3 ms | 43.95 | 43.86 |
| Sparrow, FP32 | 43.7 ms | 91.8 ms | 43.91 | 43.91 |
| MediaPipe Object Detector | 32.6 ms | 28.6 ms | 29.73 | 27.60 |
| RF-DETR Seg Nano, FP16 | 27.9 ms | 36.8 ms | 52.62 | 52.70 |
| RF-DETR Seg Nano, FP32 | 31.5 ms | 33.4 ms | 52.93 | 52.93 |
| RF-DETR Seg Small, FP16 | 31.4 ms | 41.3 ms | 54.54 | 54.69 |
| RF-DETR Seg Small, FP32 | 39.8 ms | 38.3 ms | 54.72 | 54.72 |
| YOLO26n-seg, FP16 | 24.8 ms | 38.9 ms | 43.85 | 43.88 |
| YOLO26n-seg, FP32 | 24.3 ms | 38.8 ms | 43.96 | 43.96 |
| Sparrow Seg, FP16 | 46.0 ms | 110 ms | 43.95 | 43.86 |
| Sparrow Seg, FP32 | 47.8 ms | 105 ms | 43.91 | 43.91 |
| MediaPipe Selfie | 13.4 ms | 12.7 ms |  |  |

The Sparrow rows above used Sparrow 1.0.5, with FP16 converted by this repo. Setup now installs 1.2.2 and uses Sparrow's own FP16 export, which keeps its large averages in FP32. On the RTX 4070 laptop that scored 43.92 box mAP in FP16 and 43.91 in FP32, for both Sparrow and Sparrow Seg ([results](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-sparrow-1-2-2-chrome159-photo-test.json)). The laptop was in use during that run, so its speeds are not listed.

### Video test

Each cell is the total lag, then the share of the time the result on screen was under 100 ms old. Accuracy gives the model unlimited time. A result can only appear at a screen update, so a faster screen means less lag. Both machines ran at 120 Hz. Each setting ran once, so small differences between neighboring cells may not mean anything. The files also hold the jumps, live scores and the timing of every result.

#### MacBook Pro 16" M2 Max

Files: [FP16](results/2026-12-21-macbook-pro-16-m2-max-chrome159-video-test-fp16.json), [FP32](results/2026-12-21-macbook-pro-16-m2-max-chrome159-video-test-fp32.json). One frame of the load costs about 3.5 ms (Light), 7.3 to 8.0 ms (Medium) and 14 ms (Heavy). The screen updated 120 times a second.

Boxes, scored on DanceTrack:

| Model | Accuracy | GPU free | Light | Medium | Heavy |
| --- | --- | --- | --- | --- | --- |
| RF-DETR Nano, FP16 | 72.1 | 50.0 ms, 76% | 91.6 ms, 19% | 83.3 ms, 28% | 171 ms, 0% |
| RF-DETR Nano, FP32 | 72.2 | 58.3 ms, 63% | 100 ms, 10% | 99.9 ms, 19% | 178 ms, 0% |
| RF-DETR Small, FP16 | 77.5 | 58.3 ms, 61% | 116 ms, 2% | 100.0 ms, 10% | 209 ms, 0% |
| RF-DETR Small, FP32 | 77.4 | 66.6 ms, 46% | 109 ms, 4% | 109 ms, 2% | 250 ms, 0% |
| RF-DETR Medium, FP16 | 79.0 | 66.6 ms, 73% | 117 ms, 7% | 108 ms, 3% | 242 ms, 0% |
| RF-DETR Medium, FP32 | 79.1 | 99.9 ms, 9% | 116 ms, 2% | 133 ms, 0% | 283 ms, 0% |
| YOLO26n, FP16 | 60.4 | 58.3 ms, 89% | 50.0 ms, 74% | 74.9 ms, 49% | 114 ms, 3% |
| YOLO26n, FP32 | 60.5 | 50.0 ms, 92% | 91.2 ms, 43% | 75.0 ms, 47% | 109 ms, 3% |
| Sparrow, FP16 | 64.1 | 100.0 ms, 13% | 100.0 ms, 11% | 108 ms, 6% | 221 ms, 0% |
| Sparrow, FP32 | 64.3 | 99.9 ms, 11% | 100.0 ms, 14% | 108 ms, 6% | 218 ms, 0% |
| MediaPipe Object Detector | 38.4 | 58.3 ms, 67% | 104 ms, 7% | 118 ms, 5% | 137 ms, 0% |

Outlines, scored on MOTS20:

| Model | Accuracy | GPU free | Light | Medium | Heavy |
| --- | --- | --- | --- | --- | --- |
| RF-DETR Seg Nano, FP16 | 80.2 | 50.6 ms, 84% | 75.0 ms, 58% | 91.6 ms, 22% | 208 ms, 0% |
| RF-DETR Seg Nano, FP32 | 80.3 | 74.9 ms, 65% | 83.2 ms, 44% | 107 ms, 13% | 233 ms, 0% |
| RF-DETR Seg Small, FP16 | 81.6 | 74.9 ms, 62% | 82.3 ms, 44% | 92.2 ms, 15% | 241 ms, 0% |
| RF-DETR Seg Small, FP32 | 81.7 | 83.3 ms, 32% | 91.7 ms, 22% | 110 ms, 1% | 242 ms, 0% |
| YOLO26n-seg, FP16 | 82.4 | 50.8 ms, 86% | 58.6 ms, 65% | 66.7 ms, 58% | 126 ms, 0% |
| YOLO26n-seg, FP32 | 82.3 | 51.6 ms, 86% | 59.0 ms, 77% | 59.3 ms, 76% | 133 ms, 0% |
| Sparrow Seg, FP16 | 83.3 | 91.7 ms, 21% | 91.6 ms, 17% | 96.2 ms, 11% | 217 ms, 0% |
| Sparrow Seg, FP32 | 83.3 | 91.7 ms, 19% | 92.0 ms, 15% | 96.4 ms, 13% | 201 ms, 0% |
| MediaPipe Selfie | 53.7 | 33.3 ms, 96% | 33.3 ms, 94% | 33.3 ms, 92% | 41.4 ms, 89% |

#### ROG Flow X16, RTX 4070 Laptop

Files: [FP16](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-120-hz-chrome159-video-test-fp16.json), [FP32](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-120-hz-chrome159-video-test-fp32.json). One frame of the load costs about 2.4 to 4.9 ms (Light), 5.2 to 5.5 ms (Medium) and 8.4 ms (Heavy). The screen updated 120 times a second. An earlier run with the screen at 60 Hz is also kept: [FP16](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-chrome159-video-test-fp16.json), [FP32](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-chrome159-video-test-fp32.json). In FP16, its lag was mostly 8 to 25 ms higher.

Boxes, scored on DanceTrack:

| Model | Accuracy | GPU free | Light | Medium | Heavy |
| --- | --- | --- | --- | --- | --- |
| RF-DETR Nano, FP16 | 72.2 | 66.5 ms, 69% | 66.4 ms, 74% | 66.5 ms, 63% | 100.0 ms, 9% |
| RF-DETR Nano, FP32 | 72.2 | 58.2 ms, 78% | 58.2 ms, 85% | 66.5 ms, 72% | 99.8 ms, 13% |
| RF-DETR Small, FP16 | 77.4 | 99.9 ms, 9% | 107 ms, 8% | 108 ms, 4% | 125 ms, 0% |
| RF-DETR Small, FP32 | 77.3 | 99.7 ms, 15% | 99.9 ms, 12% | 108 ms, 6% | 125 ms, 1% |
| RF-DETR Medium, FP16 | 79.0 | 108 ms, 5% | 108 ms, 4% | 116 ms, 2% | 133 ms, 0% |
| RF-DETR Medium, FP32 | 79.1 | 99.9 ms, 9% | 108 ms, 6% | 108 ms, 2% | 141 ms, 0% |
| YOLO26n, FP16 | 60.3 | 66.5 ms, 73% | 66.5 ms, 75% | 58.3 ms, 76% | 91.5 ms, 24% |
| YOLO26n, FP32 | 60.5 | 66.5 ms, 73% | 58.3 ms, 74% | 83.2 ms, 43% | 117 ms, 3% |
| Sparrow, FP16 | 64.1 | 158 ms, 0% | 148 ms, 0% | 150 ms, 0% | 167 ms, 0% |
| Sparrow, FP32 | 64.3 | 158 ms, 0% | 150 ms, 0% | 158 ms, 0% | 192 ms, 0% |
| MediaPipe Object Detector | 33.8 | 58.2 ms, 92% | 49.9 ms, 100% | 41.6 ms, 99% | 49.9 ms, 97% |

Outlines, scored on MOTS20:

| Model | Accuracy | GPU free | Light | Medium | Heavy |
| --- | --- | --- | --- | --- | --- |
| RF-DETR Seg Nano, FP16 | 80.0 | 83.2 ms, 36% | 83.3 ms, 34% | 91.5 ms, 27% | 108 ms, 5% |
| RF-DETR Seg Nano, FP32 | 80.3 | 74.9 ms, 49% | 83.2 ms, 37% | 91.6 ms, 21% | 117 ms, 2% |
| RF-DETR Seg Small, FP16 | 81.6 | 83.2 ms, 30% | 91.5 ms, 26% | 99.9 ms, 15% | 117 ms, 3% |
| RF-DETR Seg Small, FP32 | 81.7 | 83.2 ms, 36% | 91.5 ms, 26% | 100.0 ms, 11% | 125 ms, 1% |
| YOLO26n-seg, FP16 | 82.4 | 83.3 ms, 29% | 83.1 ms, 40% | 83.3 ms, 34% | 91.6 ms, 21% |
| YOLO26n-seg, FP32 | 82.3 | 91.5 ms, 26% | 91.5 ms, 22% | 99.8 ms, 15% | 117 ms, 2% |
| Sparrow Seg, FP16 | 83.3 | 158 ms, 0% | 158 ms, 0% | 158 ms, 0% | 175 ms, 0% |
| Sparrow Seg, FP32 | 83.3 | 158 ms, 0% | 160 ms, 0% | 167 ms, 0% | 192 ms, 0% |
| MediaPipe Selfie | 53.3 | 24.9 ms, 98% | 24.9 ms, 96% | 24.9 ms, 99% | 24.9 ms, 97% |

#### Close up clips and the 0.3 cutoff

RF-DETR Seg Nano, FP16, with the GPU free and the screen at 120 Hz. One run each.

| Clips | Machine | Accuracy | Live score | People found | Total lag | Could do |
| --- | --- | --- | --- | --- | --- | --- |
| Close up | [MacBook Pro 16" M2 Max](results/2026-12-21-macbook-pro-16-m2-max-cutoff-0-3-chrome159-close-up-test-fp16.json) | 92.7 | 78.6 | 100% | 50 ms | 31/s |
| Close up | [ROG Flow X16](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-1-external-cutoff-0-3-chrome159-close-up-test-fp16.json) | 92.4 | 77.9 | 100% | 83 ms | 23/s |
| Street | [MacBook Pro 16" M2 Max](results/2026-12-21-macbook-pro-16-m2-max-cutoff-0-3-chrome159-video-test-fp16.json) | 81.0 | 74.2 | 82% | 58 ms | 31/s |
| Street | [ROG Flow X16](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-120-hz-cutoff-0-3-chrome159-video-test-fp16.json) | 80.8 | 70.9 | 81% | 83 ms | 22/s |

The other outline models on the close up clips, all on the M2 Max:

| Model | Accuracy | Live score | Total lag |
| --- | --- | --- | --- |
| YOLO26n-seg | 91.8 | 77.5 | 50 ms |
| Sparrow Seg | 85.0 | 72.3 | 92 ms |
| MediaPipe Selfie | 81.3 | 75.4 | 33 ms |

### Blind test

One person on the ROG Flow X16, with RF-DETR Seg Nano and three tries at each setting. Treat it as a hint, not a rule.

| What changed | Never bothered | Sometimes | Every time |
| --- | --- | --- | --- |
| Outline falls behind | 79 ms | 106 to 132 ms | 155 ms and up |
| Whole camera picture is late | Up to 231 ms | | 281 ms |
| Fewer masks a second | 15 to 20/s | 30/s (1 of 3) | 10/s and below |
| Fewer masks a second, picture held | 12/s and up | 6 to 10/s | |

- **Holding the camera picture until its mask is ready hides far more delay** than letting the mask trail a live picture.
- The late picture did not look wrong until 281 ms, but the same person noticed it slipping behind the beat of music from about 150 ms.

Files: [first three tests](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-120-hz-chrome159-delay-test.json), [picture held](results/2026-12-21-rog-flow-x16-rtx-4070-laptop-held-picture-chrome159-delay-test.json).

### Adding your results

1. Run the full test as described above and press **Save to results folder**. It writes `results/<date>-<machine>-<browser>-<test>.json`, for example `2026-12-21-rog-flow-x16-chrome159-photo-test.json`. The video test runs one precision at a time, so its files end in `-video-test-fp16` or `-video-test-fp32`. Save each run before starting the next.
2. Photo test files from before the video test have no `-photo-test` ending. Both kinds are fine.
3. Add a `hardware` block at the top with what the browser cannot see: the exact machine, GPU core count or GPU model, memory, OS, browser version, and whether it was plugged in. Leave the measured values as they are.
4. Add your numbers to the tables above, linking to your files, and open a pull request. Only results whose RF-DETR box accuracy matches in the photo test are accepted.

## Packing a model for a small download

`python scripts/pack8.py public/models/seg-nano-fp16.onnx` writes a `.pack8` file with each weight stored in 8 bits. `unpack8` in `src/lib/pack8.ts` turns it back into an FP16 `.onnx` in the page, so the model runs as fast as before. It takes about half a second for Seg Nano: run it in a worker, once, and keep the result in Cache Storage. The format is described at the top of the script. Serve the file with Brotli.

The rounding is permanent, so measure the rebuilt model. `--check` also writes it, as `<name>-from8.onnx`. RF-DETR Seg Nano on the ROG Flow X16, with the GPU free, one run each:

| Model | Download | mAP@50:95 | Close up accuracy | Street accuracy | Model only |
| --- | --- | --- | --- | --- | --- |
| FP16 | 61.8 MB | 52.66 | 92.4 | 80.8 | 34.1 ms |
| Packed, with Brotli | 28.1 MB | 52.71 | 93.1 | 80.7 | 35.3 ms |

### Compared with RF-DETR's INT8 export

RF-DETR can export INT8 itself (`setup.py --int8`). It does the matrix math in 8 bits and needs calibration images, so it changes the model, not just the download. Packing keeps the FP16 model and only shrinks what is sent. Size and accuracy:

| Seg Nano | Download, with Brotli | mAP@50:95 | Measured on |
| --- | --- | --- | --- |
| FP16 | 56.4 MB | 52.66 | ROG Flow X16, in the page |
| Packed, rebuilt as FP16 | 28.1 MB | 52.71 | ROG Flow X16, in the page |
| INT8 | 27.4 MB | 51.70 | ONNX Runtime in Python, CPU |

Both download at about the same size, but INT8 costs 1.2 mAP on Seg Nano and 0.75 on Nano. In the browser, INT8 Nano scored 51.28 against 51.37 in Python, so the page decodes it correctly.

#### Speed on WebGPU

MacBook Pro 16" M2 Max, Chrome 159, on AC power. Each cell is the photo test's speed, then mAP@50:95.

| Model | Nano | Seg Nano |
| --- | --- | --- |
| [FP16](results/2026-12-31-macbook-pro-16-m2-max-chrome159-photo-test.json) | 20.3 ms, 51.99 | 27.8 ms, 52.62 |
| [Packed, rebuilt as FP16](results/2026-12-31-macbook-pro-16-m2-max-pack8-chrome159-photo-test.json) | 20.4 ms, 52.07 | 27.7 ms, 53.00 |
| [INT8](results/2026-12-31-macbook-pro-16-m2-max-chrome159-photo-test.json) | 149 ms, 51.24 | 210 ms, 51.90 |
| [INT8, ONNX Runtime Web 1.33.0-dev.20261112](results/2026-12-31-macbook-pro-16-m2-max-ort-1-33-dev-chrome159-photo-test.json) | 28.4 ms, 51.05 | 39.6 ms, 52.14 |

ROG Flow X16, RTX 4070 Laptop, Chrome 159, on AC power:

| Model | Nano | Seg Nano |
| --- | --- | --- |
| [FP16](results/2027-01-02-rog-flow-x16-rtx-4070-laptop-chrome159-photo-test.json) | 25.5 ms, 52.00 | 35.0 ms, 52.66 |
| [Packed, rebuilt as FP16](results/2027-01-02-rog-flow-x16-rtx-4070-laptop-chrome159-photo-test.json) | 26.0 ms, 51.92 | 35.2 ms, 52.71 |
| [INT8](results/2027-01-02-rog-flow-x16-rtx-4070-laptop-chrome159-photo-test.json) | 658 ms, 50.87 | 868 ms, 51.92 |
| [INT8, ONNX Runtime Web 1.33.0-dev.20261112](results/2027-01-02-rog-flow-x16-rtx-4070-laptop-ort-1-33-dev-chrome159-photo-test.json) | 70.5 ms, 50.96 | 75.0 ms, 51.85 |

INT8 is slow because ONNX Runtime Web 1.31.1 cannot run `QuantizeLinear` on WebGPU. Those steps run on the CPU, so on the M2 Max Nano copies data from the GPU to the CPU 143 times a frame, against 2 for FP16. [Removing them](results/2026-12-31-macbook-pro-16-m2-max-int8-weights-only-chrome159-photo-test.json) and keeping the 8-bit weights took Nano from 152 to 22.4 ms.

[onnxruntime #33683](https://github.com/microsoft/onnxruntime/pull/33683) adds the missing step. In the preview build that has it, INT8 still takes about 1.3 times as long as FP16 on the M2 Max. On the RTX 4070 laptop it takes 2.1 to 2.8 times as long as FP16 on 1.31.1, since FP16 was not timed on the preview build there. Measure again when it is released.

## Live preview

Runs one model on your camera with the GPU load and an extra delay on sliders, and shows the lag, real time and jumps as they change. The load's picture goes on people or behind them, so a slow model shows up as an effect that trails behind you. The camera picture never leaves the machine.

**Blind test** finds how much delay you notice. It shows each setting three times in a random order with the numbers hidden, and you answer **Fine** or **Bothers me**. Use the model you plan to ship. The delays are added to its own lag, so the results also list the total.

| Test | What changes |
| --- | --- |
| Outline falls behind | The camera stays live and the mask trails it |
| Fewer masks a second | The mask updates less often |
| Whole camera picture is late | Each camera frame waits for its mask, so the outline fits but the picture is late |
| Fewer masks a second, picture held | The outline always fits, but the camera picture updates only as often as the mask |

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

The code is Apache 2.0. Model weights, photos and videos are downloaded by `setup.py`, keep their own licenses, and are not part of this repo. DanceTrack's and MOTS20's annotations are for scoring only, and MOTS20's are non-commercial. [DAVIS 2017](https://davischallenge.org/davis2017/code.html) is CC BY-NC 4.0, and [FaceSeg](https://data.mendeley.com/datasets/n7cb3f53g9/1) is CC BY 4.0.
