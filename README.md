# ArtReal

ArtReal checks whether an image was likely made with AI. It shows its evidence, says "inconclusive" when it can't tell, and is built to avoid falsely accusing human artists.

![ArtReal showing a result](docs/screenshot.jpg)

## What it checks

- **Visual patterns.** A neural network scores five versions of the image (original, cropped, recompressed, shrunk). If they disagree, the result is inconclusive.
- **Content Credentials.** Signed C2PA records are verified against the official trust list.
- **AI markers and metadata.** Traces left by tools like Stable Diffusion or ComfyUI are shown separately and never change the verdict, because anyone can edit them. Missing metadata is never treated as a sign of AI.

Uploads stay in memory. They are never saved, logged or sent anywhere.

## Run it

Needs Python 3.12. No GPU required.

```
python -m venv .venv
.venv/Scripts/activate        # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m artreal.server
```

Open http://localhost:7860. Supports PNG, JPEG, WebP, BMP, TIFF, HEIC and AVIF up to 25 MB.

## Results

Tested once on 842 images that were not used for training or for setting the limits:

| | Tested | Called AI | Inconclusive | Called human |
|---|---|---|---|---|
| Human art | 204 | 1 (0.5%) | 20 (9.8%) | 183 (89.7%) |
| Human photographs | 188 | 17 (9.0%) | 41 (21.8%) | 130 (69.1%) |
| All AI images | 450 | 301 (66.9%) | 109 (24.2%) | 40 (8.9%) |
| AI art that can pass as human | 103 | 64 (62.1%) | 22 (21.4%) | 17 (16.5%) |

The last row is part of the row above it. ArtReal misses AI images in exchange for few false accusations. It is weakest on modern photographs, ink drawings and pencil sketches. Full method and results: [docs/EVALUATION.md](docs/EVALUATION.md).

## Project layout

- `artreal/` server, detector, provenance checks and report
- `static/` website
- `models/artreal.onnx` the detector
- `evaluation/` scripts for data, training, limits and testing
- `tests/` run with `pip install -r requirements-dev.txt`, then `pytest`

## Deploy

`Dockerfile` and `render.yaml` are included. The container has not been tested on a live host yet.

## Credits

The detector is a public MIT-licensed model with a new decision layer trained for this project. AI coding tools helped build it. See [THIRD_PARTY.md](THIRD_PARTY.md).
