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

The backend is Python and FastAPI, and the website is plain HTML, CSS and JavaScript. The detector joins two open networks: one trained to spot traces of AI, and Google's SigLIP 2, which looks at the whole picture. We trained our own decision layer on top of them with 21,937 images: museum art, sketches, digital art, phone and camera photos, and output from more than 50 AI models. It runs on a normal laptop CPU with no GPU. Content Credentials are checked with the C2PA library. AI coding tools helped us build it.

## Challenges we ran into

Our first version was confident that a real 2015 digital painting by David Revoy was AI. It had been trained on very little digital art. We added digital art uploaded before June 2022, when AI image generators became common. That painting now narrowly comes back "likely human". His other pages were among the images we used to set the limits, so this is not a test result.

The worst bug was silent. A graphics card setting made one network give wrong numbers during training, and the results still looked good. We only caught it because we checked that the app and the training code gave the same score for the same image. They didn't, so we threw the data away and collected it all again.

## Accomplishments that we're proud of

We locked every setting before opening the final test of 1,255 images. We ran two open detectors on the same images.

- **89.2% accuracy**, compared with 82.2% and 75.9% for the other two.
- **6.0% of human images wrongly called AI**, compared with 26.2% and 41.1%.
- **84.1% of AI images caught.** The others catch more (91.2% and 94.0%), but they accuse four to seven times as many people.
- With every detector set to wrongly flag 5% of human images, ArtReal catches 80% of AI images. The others catch 61% and 42%.

Every result is published, including the mistakes.

## What we learned

"Accuracy" hides who gets hurt. Our errors are not spread evenly: photos, sketches, watercolors and ink paintings are almost never flagged, but 37 of 250 human digital artworks were. The other detectors flagged 155 and 185 of the same 250, so this is a hard problem for everyone, and it falls on the artists who get accused most.

## What's next for ArtReal

Far more digital art in training, shared by artists who agree to it, testing with working artists, and a way for artists to attach their sketches and process files to a result.

## Built with

python, fastapi, onnx, scikit-learn, c2pa, javascript, html, css
