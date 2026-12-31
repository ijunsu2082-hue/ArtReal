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
- David Revoy's 2015 digital painting: inconclusive. Say: "Our first version called this AI. That's why we rebuilt it."
- Scroll down: evidence, credentials, limitations, and "Is this your own work?"

**4. How it works (4:15 to 5:00)**
- Five versions of each image are scored. If they disagree, no verdict.
- Signed Content Credentials are checked separately.
- Missing metadata never counts against you. Uploads are never saved.

**5. Does it work? (5:00 to 6:15)**
- 842 test images, settings locked before we looked.
- 1 of 204 human artworks wrongly flagged.
- 4.6% of all human images flagged. The detector we started from flagged 23%.
- The cost: we catch 67% of AI images, and the original catches 85%.
- 103 AI images in human art styles: 64 caught, 22 inconclusive, 17 missed.
- Say the weak spots out loud: modern photos and ink drawings.

**6. Close (6:15 to 7:00)**
- Next: better photos and line art, and testing with working artists.
- Last line: "We'd rather say 'we don't know' than ruin someone's name."

## Questions to expect

- **Did you train the model yourself?** We trained the final decision layer. The rest is an open MIT-licensed model, credited in the repo.
- **Why miss a third of AI images?** We set a strict limit so few people get falsely accused. About a quarter come back inconclusive and 9% are wrongly called human.
- **Can someone fool it?** Yes. Filters, heavy edits and new generators can. That's why it never claims proof.
- **Did you use AI to build this?** Yes, AI coding tools. Be ready to explain the parts in your own words.
- **Why not just use metadata?** Most sites strip it, and anyone can edit it. Only signed credentials can change the verdict.
