# ArtReal API contract

`GET /` serves `static/index.html`. `GET /static/*` serves assets. `GET /examples/*` serves demo images.

`GET /api/health` -> `{"status":"ok","model_loaded":true}`

`GET /api/examples` -> contents of `examples/examples.json`: `[{"file","title","truth":"ai"|"human","credit","license","source_url"}]` (empty list if the file is absent).

`GET /api/evaluation` -> contents of `evaluation/results.json`, or 404 `{"error":{"code":"not_available",...}}`.

`POST /api/analyze` multipart field `file`. Success 200:

```json
{
  "verdict": "likely_ai | likely_human | inconclusive",
  "basis": "model | provenance",
  "headline": "short plain sentence",
  "file": {"name":"a.png","format":"PNG","mime":"image/png","width":1024,"height":1024,"bytes":123456,"megapixels":1.05},
  "detector": {
    "score": 0.97, "spread": 0.04, "verdict": "likely_ai",
    "thresholds": {"ai_at":0.781,"human_at":0.397,"max_spread":0.6,"calibrated":true},
    "views": [{"id":"original","label":"Original","score":0.98}],
    "regions": {"rows":3,"cols":3,"scores":[0.9]},
    "inference_ms": 1900
  },
  "provenance": {
    "content_credentials": {
      "status": "none | valid | untrusted | invalid | unreadable",
      "declares_ai": false, "declares_capture": false,
      "issuer": null, "generator": null, "signed_at": null,
      "source_types": [], "actions": [], "detail": "plain sentence"
    },
    "ai_markers": [{"source":"PNG text","field":"parameters","value":"...","tool":"Stable Diffusion WebUI"}],
    "metadata": [{"group":"Camera","field":"Model","value":"..."}],
    "has_metadata": false,
    "summary": "plain sentence"
  },
  "findings": [{"kind":"model|robustness|provenance|metadata|quality","tone":"ai|human|neutral|caution","title":"...","detail":"..."}],
  "limitations": ["..."]
}
```

`regions` is row-major over a 3x3 grid of overlapping crops. `score` is a raw model score, never called a probability.

Rules
- Model evidence and provenance evidence stay in separate fields.
- `verdict` equals `detector.verdict` with basis `model`, except when Content Credentials have status `valid` and `declares_ai` is true: then `likely_ai` with basis `provenance`.
- Unsigned AI markers, `untrusted` credentials and camera metadata are shown as findings and never change the verdict, because they can be forged.
- Missing metadata is `neutral`, never a sign of AI.
- GPS coordinates and serial numbers are never returned. If location data exists, say only that it exists.

Errors use `{"error":{"code","message"}}`: 400 `empty_file`, 404 `not_found`, 405 `method_not_allowed`, 413 `too_large` (over 25 MB) or `too_many_pixels` (over 80 MP), 415 `unsupported_format`, 422 `corrupt_image` or `too_small` (short side under 64 px, or longer than 100:1), 429 `busy`, 500 `internal`.

Uploads are processed in memory, never written to disk, logged or sent to a third party.
