# 7-minute presentation outline

Run ArtReal locally before the call and keep the demo images open. Time each part when you practice.

**1. The problem (0:00 to 1:00)**
- In 2023, artist Ben Moran was banned from r/Art because a painting "looked like AI". It was real.
- In one study, people judged AI images correctly only 62% of the time.
- Say: "A wrong guess here costs a real person their reputation."

**2. The idea (1:00 to 1:45)**
- Most detectors give you one percentage. You can't argue with it or check it.
- ArtReal gives three possible answers, including "inconclusive", and shows why.

**3. Live demo (1:45 to 4:15)**
- AI watercolor: likely AI. Point out the line saying it's not grounds for an accusation.
- Still life from 1772: likely human.
- David Revoy's 2015 digital painting: likely human, but only just. Say: "Our first version called this AI. That's why we rebuilt it."
- Scroll down: evidence, credentials, limitations, and "Is this your own work?"

**4. How it works (4:15 to 5:00)**
- Two networks: one looks for tiny traces, one looks at the whole picture. We trained the decision layer on 21,937 images.
- Five versions of each image are scored. If they disagree, no verdict.
- Signed Content Credentials are checked separately.
- Missing metadata never counts against you. Uploads are never saved.

**5. Does it work? (5:00 to 6:15)**
- 1,255 test images, settings locked before we looked.
- 89% accuracy. Two open detectors got 82% and 76% on the same images.
- We wrongly flag 6% of human images. They flag 26% and 41%.
- The cost: we catch 84% of AI images, they catch 91% and 94%.
- Say the weak spot out loud: 37 of 250 human digital artworks were flagged. The others flagged 155 and 185.

**6. Close (6:15 to 7:00)**
- Next: more digital art from artists who agree to share it, and testing with working artists.
- Last line: "We'd rather say 'we don't know' than ruin someone's name."

## Questions to expect

- **Did you train the model yourself?** We trained the decision layer on 21,937 images. The two networks under it are open models, credited in the repo.
- **Is it better than Hive or other paid tools?** We don't know. We only tested open detectors.
- **Why not catch more AI?** We could, by accusing more real people. About 10% of AI images come back inconclusive and 6% are wrongly called human.
- **Can someone fool it?** Yes. Filters, heavy edits and new generators can. That's why it never claims proof.
- **Did you use AI to build this?** Yes, AI coding tools. Be ready to explain the parts in your own words.
- **Why not just use metadata?** Most sites strip it, and anyone can edit it. Only signed credentials can change the verdict.
