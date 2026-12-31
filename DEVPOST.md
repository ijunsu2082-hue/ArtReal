# ArtReal

**Tagline:** An AI image checker that shows its evidence, admits doubt, and tries not to accuse human artists.

## Inspiration

In January 2023, digital artist Ben Moran was [banned from r/Art](https://www.vice.com/en/article/artist-banned-from-art-reddit) because a moderator thought their painting looked like AI. It wasn't. In 2024 the opposite happened: photographer Miles Astray [won an award in an AI image contest](https://www.cbsnews.com/news/real-photo-ai-competition-flamingone-miles-astray) with a real photo, and was disqualified.

People are bad at this. In [one study with about 287,000 judgments](https://arxiv.org/abs/2507.18640), people were right 62% of the time. A detector that is confidently wrong makes it worse, because an artist can't argue with a percentage.

## What it does

Drop in an image and ArtReal hangs it in a gallery frame. The wall label gives one of three answers: likely AI, likely human, or inconclusive. Below it you see:

- what the detector saw, and whether cropping, shrinking or recompressing the image changed its mind
- whether the file carries signed Content Credentials, and whether they check out
- any traces of AI tools or camera data in the file
- what could be wrong with the result
- if it's your own work, what you can show to prove it

Missing metadata is never held against an image, and uploads are never saved.

## How we built it

The backend is Python and FastAPI, and the website is plain HTML, CSS and JavaScript. We started from an open MIT-licensed detector and trained our own decision layer on 1,775 images: museum art, photographs, digital paintings, and output from recent AI generators. It runs on a normal laptop CPU with no GPU. Content Credentials are checked with the C2PA library. AI coding tools helped us build it.

## Challenges we ran into

Our first version was confident that a real 2015 digital painting by David Revoy was AI. The base model's listed "human" training images were stock photos, everyday photos and WikiArt, with no digital painting set. We added digital art uploaded before June 2022, when AI image generators became common, and split it by artist so no one appears in both training and testing. That same painting now comes back "inconclusive" instead of "likely AI".

## Accomplishments that we're proud of

We locked every setting before opening the final test of 842 images. Results:

- **1 of 204** human artworks was wrongly called AI.
- Across all human images, 4.6% were wrongly called AI. The detector we started from, at its published setting, wrongly flagged 23.0% of the same images.
- We tested 103 AI images in human art styles: 64 caught, 22 inconclusive, 17 missed. Every result is published, including the misses.

The cost is that ArtReal catches fewer AI images: 66.9%, compared with 84.7% for the detector we started from.

## What we learned

"Accuracy" hides who gets hurt. Two detectors can score about the same while one accuses five times as many real people. We also learned where ours fails: modern photographs get flagged too often, and AI ink drawings and pencil sketches slip through.

## What's next for ArtReal

Better handling of modern photos and line art, testing with working artists, and a way for artists to attach their sketches and process files to a result.

## Built with

python, fastapi, onnx, scikit-learn, c2pa, javascript, html, css
