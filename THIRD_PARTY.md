# Third-party work

| What | Source | License |
|---|---|---|
| Base detector inside `models/artreal.onnx` | [Thermostatic/community-forensics-frontier-detector-2026-08](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08), a fine-tune of [OwensLab/commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) | MIT |
| C2PA trust lists in `artreal/trust/` | [c2pa-org/conformance-public](https://github.com/c2pa-org/conformance-public) | CC BY 4.0 |
| Test images in `tests/fixtures/` | See `tests/fixtures/SOURCES.md` | See that file |
| EB Garamond font | See `static/fonts/OFL-eb-garamond.txt` | SIL OFL 1.1 |
| Demo images in `examples/` | Credits in `examples/examples.json` | CC0, public domain, CC BY 4.0, Apache-2.0 |

ArtReal replaces the base detector's final decision layer with one trained for this project. The rest of the base network is unchanged.

The training and test images are not included in this repository. The scripts in `evaluation/` download them from their original sources.
