# How ArtReal was tested

Raw numbers: [`evaluation/results.json`](../evaluation/results.json). Every test image with its result, including every mistake: [`evaluation/per_image.csv`](../evaluation/per_image.csv).

## Method

1. **Train.** A new decision layer was trained on 1,775 images (885 human, 890 AI) on top of a frozen open-source network.
2. **Set the limits.** A separate 356 images were used to choose the version and set the limits: at most 2% of human images called AI, and at most 5% of AI images called human.
3. **Lock.** The model and limits were fingerprinted before the test.
4. **Test once.** 842 different images: 392 human and 450 AI, from more than 20 AI models and versions.

No file appears in both the tuning and test sets, and training images came from different archive files. For OpenGameArt digital art, no artist appears in more than one set.

All images were resized and recompressed the same way for the main result, so the detector can't win by noticing file quality.

## Main result

| | |
|---|---|
| Accuracy | 80.2% |
| Precision | 94.4% |
| Recall (AI caught) | 66.9% |
| F1 | 0.783 |
| False positive rate (human called AI) | 4.6% (95% interval 2.9% to 7.1%) |
| False negative rate (AI missed or inconclusive) | 33.1% |
| AUC | 0.936 |
| Time per image | 2.8 s on a 6-core desktop CPU |

| | Called AI | Not called AI |
|---|---|---|
| AI images | 301 | 149 (109 inconclusive, 40 called human) |
| Human images | 18 | 374 (61 inconclusive, 313 called human) |

These numbers count "inconclusive" as not called AI. When ArtReal did give an answer, it was right 91.4% of the time (614 of 672).

The false positive rate came out higher than the 2% target. Almost all of the difference is modern photographs.

## By type

| | Tested | Called AI | Inconclusive | Called human |
|---|---|---|---|---|
| Traditional art | 80 | 0 | 4 | 76 |
| Illustration and print | 50 | 0 | 0 | 50 |
| Digital art (many artists) | 40 | 0 | 6 | 34 |
| Digital painting (David Revoy) | 34 | 1 | 10 | 23 |
| Photography | 100 | 5 | 19 | 76 |
| Modern photos | 68 | 12 | 22 | 34 |
| Historic photographs | 20 | 0 | 0 | 20 |

## AI art that can pass as human

103 AI images in watercolor, oil, ink, pencil, anime and similar styles: **64 caught, 22 inconclusive, 17 missed.** They were picked by dataset and prompt keywords, not by looking at results, so a few don't look hand-made.

## Against the original detectors

| | Human called AI | AI caught | AUC |
|---|---|---|---|
| ArtReal | 4.6% | 66.9% | 0.936 |
| The model we started from, at its published limit | 23.0% | 84.7% | 0.892 |
| Community Forensics, cutoff 0.5 | 1.0% | 4.2% | 0.586 |

## After common changes

| | Human called AI | AI caught | AI called human |
|---|---|---|---|
| Original files | 3.3% | 66.4% | 8.0% |
| Shrunk and compressed, like social media | 4.9% | 59.8% | 15.1% |
| Cropped | 2.3% | 59.3% | 10.2% |
| Color and sharpness edits | 3.8% | 59.3% | 11.6% |
| Screenshot | 0.3% | 45.6% | 19.1% |

## What it gets wrong

- **Modern photographs** are flagged most: 17 of the 18 human images wrongly called AI are photos.
- **Ink drawings, pencil sketches and vintage-style paintings** made by AI slip through most.
- **Real photos partly edited with AI** are unreliable. Of 67, 14 were called AI, 21 inconclusive and 32 human.
- **Screenshots** hide many AI images.

## Changes made along the way

An early version called a real 2015 digital painting by David Revoy AI. The final test had not been scored yet. We added 77 digital works by other artists to training, retrained, and set the limits again. Because Revoy's work prompted that change, his 34 pages are listed separately above. We also replaced 25 duplicate comic pages found in the test set before scoring it.

## Limits of this test

- Dates and museum records are our evidence that human images are human. They were not checked one by one.
- Some AI generators in the test (GPT Image, Qwen) also appear in training, with different images. For generators our layer never trained on, 68.9% of images were caught (155 of 225). The base network may have seen earlier versions of some of them.
- Many generators have fewer than 10 images, so results for a single generator are rough.
- One dataset's human and AI images may differ in subject as well as origin.

## Run it again

```
pip install -r requirements-dev.txt
python evaluation/fetch.py
python evaluation/digital_art.py dev 80
python evaluation/digital_art.py test 60
python evaluation/features.py
python evaluation/train_head.py
python evaluation/embed.py dev standard
python evaluation/embed.py dev social
python evaluation/calibrate.py
python evaluation/build_model.py
python evaluation/embed.py test standard
python evaluation/embed.py partial standard
python evaluation/evaluate.py
```

Some sources change over time, so a fresh download may not match ours exactly.
