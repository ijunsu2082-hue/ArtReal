# How ArtReal was tested

Raw numbers: [`evaluation/results.json`](../evaluation/results.json). Every test image by fingerprint and source, with its result, including every mistake: [`evaluation/per_image.csv`](../evaluation/per_image.csv).

## Method

1. **Train.** A decision layer was trained on 21,937 images (12,441 human, 9,496 AI) on top of two frozen open networks.
2. **Set the limits.** A separate 2,478 images were used to choose the version and set the limits: at most 2% of human images called AI, and at most 5% of AI images called human.
3. **Lock.** The model and limits were fingerprinted before the test.
4. **Test once.** 1,255 different images: 650 human and 605 AI.

No file appears in more than one set. The images used for the limits include 34 comic pages by David Revoy, whose painting is one of the demos. All images were resized and recompressed the same way for the main result, so the detector can't win by noticing file quality.

## Main result

| | |
|---|---|
| Accuracy | 89.2% |
| Precision | 92.9% |
| Recall (AI caught) | 84.1% |
| F1 | 0.883 |
| False positive rate (human called AI) | 6.0% (95% interval 4.4% to 8.1%) |
| False negative rate (AI missed or inconclusive) | 15.9% |
| AUC | 0.954 |
| Time per image | about 4 s on a 6-core desktop CPU |

| | Called AI | Not called AI |
|---|---|---|
| AI images | 509 | 96 (61 inconclusive, 35 called human) |
| Human images | 39 | 611 (96 inconclusive, 515 called human) |

These numbers count "inconclusive" as not called AI. When ArtReal did give an answer, it was right 93.3% of the time (1,024 of 1,098).

The false positive rate is above the 2% target because this test has far more digital art than the images used to set the limits.

## By type

| | Tested | Called AI | Inconclusive | Called human |
|---|---|---|---|---|
| Photographs | 250 | 1 | 28 | 221 |
| Digital art | 250 | **37** | 62 | 151 |
| Sketches | 50 | 0 | 0 | 50 |
| Watercolor | 50 | 0 | 5 | 45 |
| Ink painting | 50 | 1 | 1 | 48 |
| Community AI images | 295 | 261 | 22 | 12 |
| New AI models (6) | 180 | 148 | 20 | 12 |
| GPT Image posters and charts | 30 | 26 | 4 | 0 |
| Midjourney 7 | 100 | 74 | 15 | 11 |

## Against other detectors

Same images. The open detectors use their published or default cutoff.

| | Accuracy | Human called AI | AI caught | AUC |
|---|---|---|---|---|
| **ArtReal** | 89.2% | 6.0% | 84.1% | 0.954 |
| ArtReal, second version | 88.3% | 9.5% | 86.0% | 0.946 |
| ArtReal, first version | 77.6% | 10.5% | 64.8% | 0.874 |
| [OpenFake SwinV2](https://huggingface.co/s-gehring/openfake-swinv2b) | 82.2% | 26.2% | 91.2% | 0.920 |
| [Frontier Aug 2026](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08) | 75.9% | 41.1% | 94.0% | 0.868 |

AI caught when every detector wrongly flags the same share of human images:

| Human images flagged | ArtReal | OpenFake SwinV2 | Frontier |
|---|---|---|---|
| 1% | 44% | 28% | 12% |
| 2% | 57% | 38% | 29% |
| 5% | 80% | 61% | 42% |

Human digital art wrongly flagged, of 250: ArtReal 37, its second version 57, its first version 20, OpenFake SwinV2 155, Frontier 185. The first version flagged fewer digital works but also flagged 47 of 250 photographs and missed a third of AI images.

Paid services were not tested.

## After common changes

| | Human called AI | AI caught | AI called human |
|---|---|---|---|
| Original files | 5.1% | 86.3% | 5.3% |
| Shrunk and compressed, like social media | 6.2% | 81.2% | 5.8% |
| Cropped | 4.0% | 79.0% | 4.8% |
| Color and sharpness edits | 5.9% | 81.5% | 5.3% |
| Screenshot | 5.2% | 83.3% | 5.5% |

## The earlier test

This was the second final test. The first had 1,280 images from the same kinds of sources, scored on the second version: 93.0% accuracy, 4.4% of human images called AI, 90.3% of AI caught. It also showed that 22 of 100 human digital artworks were flagged. We added more digital art, retrained, moved those images into the set used for limits, and ran a new test on new images. We report the second test because the final version never saw it. The earlier results are in [`evaluation/history`](../evaluation/history).

## What it gets wrong

- **Digital art by people** is flagged far more than anything else: 37 of the 39 human images wrongly called AI.
- **AI models it never trained on** are caught less often: 142 of 188 (75.5%).
- **Real photos partly edited with AI** are mostly called human. Of 67, 4 were called AI, 11 inconclusive and 52 human.

## Limits of this test

- The human art comes from the Human-Art dataset, whose files date from 2023. A few pieces labelled human could be AI, and ArtReal's real error rate on digital art could be a little lower than shown.
- A third of the human images are digital art. A test with a different mix would give different totals, so the results by type matter more than the headline.
- The final test uses new images, but from the same collections as the earlier test, which helped set the limits.
- Some AI generators in the test also appear in training, with different images. The networks underneath may have seen earlier versions of others.
- Many generators have fewer than 40 images, so results for a single generator are rough.

## A bug we caught

A graphics card setting made the second network give wrong numbers while collecting training data. The results looked good, but the app and the training code disagreed on the same images. We fixed the setting, deleted the data and collected it again. Scores now differ by about 0.1 at most on the raw scale, on 12 images checked.

## The code

`evaluation/` holds the scripts: `sources.py` and `museums.py` (training images), `embed.py` (images for the limits), `train_head.py`, `calibrate.py`, `build_model.py`, `fresh.py` (final test) and `evaluate.py`. Images are streamed and only numbers are kept. Some sources change over time, so a new run will not match ours exactly.
