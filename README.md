# ArtReal

ArtReal checks whether an image was likely made with AI. It shows its evidence, says "inconclusive" when it can't tell, and is built to avoid falsely accusing human artists.

![ArtReal showing a result](docs/screenshot.jpg)

## What it checks

- **Visual patterns.** Two neural networks score the image. One looks for fine traces in five versions of it (original, two ends, recompressed, shrunk), the other looks at the whole picture. If they disagree, the result is inconclusive.
- **Content Credentials.** Signed C2PA records are verified against the official trust list.
- **AI markers and metadata.** Traces left by tools like Stable Diffusion or ComfyUI are shown separately and never change the verdict, because anyone can edit them. Missing metadata is never treated as a sign of AI.

Uploads stay in memory. They are never saved, logged or sent anywhere.

## Run it

Needs Python 3.12 and about 1 GB of free memory. No GPU required. Each image takes about 4 seconds on a 6-core desktop.

```
python -m venv .venv
.venv/Scripts/activate        # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m artreal.server
```

Open http://localhost:7860. Supports PNG, JPEG, WebP, BMP, TIFF, HEIC and AVIF up to 25 MB.

## Results

Tested once on 1,255 images that were not used for training or for setting the limits:

| | Tested | Called AI | Inconclusive | Called human |
|---|---|---|---|---|
| Human art | 400 | 38 (9.5%) | 68 (17.0%) | 294 (73.5%) |
| Human photographs | 250 | 1 (0.4%) | 28 (11.2%) | 221 (88.4%) |
| All AI images | 605 | 509 (84.1%) | 61 (10.1%) | 35 (5.8%) |

Against two open detectors on the same images:

| | Accuracy | Human called AI | AI caught |
|---|---|---|---|
| **ArtReal** | **89.2%** | **6.0%** | 84.1% |
| OpenFake SwinV2 | 82.2% | 26.2% | 91.2% |
| Frontier Aug 2026 | 75.9% | 41.1% | 94.0% |

The weak spot is modern digital art: 37 of 250 human pieces were wrongly called AI. Paid services were not tested. Full method and results: [docs/EVALUATION.md](docs/EVALUATION.md).

## Project layout

- `artreal/` server, detector, provenance checks and report
- `static/` website
- `models/` the two networks
- `evaluation/` scripts for data, training, limits and testing
- `tests/` run with `pip install -r requirements-dev.txt`, then `pytest`

## Deploy

`Dockerfile` and `render.yaml` are included. The container has not been tested on a live host yet, and needs about 1 GB of memory, so most free plans are too small.

## Credits

The detector combines two public networks with a decision layer trained for this project. AI coding tools helped build it. See [THIRD_PARTY.md](THIRD_PARTY.md).
