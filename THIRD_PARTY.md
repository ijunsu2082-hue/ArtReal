# Third-party work

| What | Source | License |
|---|---|---|
| Base detector inside `models/artreal.onnx` | [Thermostatic/community-forensics-frontier-detector-2026-08](https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08), a fine-tune of [OwensLab/commfor-model-384](https://huggingface.co/OwensLab/commfor-model-384) | MIT |
| Whole-picture network in `models/artreal-whole*` | Google [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-384), ONNX version by [onnx-community](https://huggingface.co/onnx-community/siglip2-base-patch16-384-ONNX) | Apache-2.0, see `licenses/Apache-2.0.txt` |
| C2PA trust lists in `artreal/trust/` | [c2pa-org/conformance-public](https://github.com/c2pa-org/conformance-public) | CC BY 4.0 |
| Test images in `tests/fixtures/` | See `tests/fixtures/SOURCES.md` | See that file |
| EB Garamond font | See `static/fonts/OFL-eb-garamond.txt` | SIL OFL 1.1 |
| Demo images in `examples/` | Credits in `examples/examples.json` | CC0, public domain, CC BY 4.0, Apache-2.0 |

Changes: ArtReal reads several middle layers of both networks and adds a decision layer trained for this project. Their own weights are unchanged.

The training and test images are not included in this repository. The scripts in `evaluation/` download them from their original sources.
