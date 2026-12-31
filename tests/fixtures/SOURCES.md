# Test image sources

Every image here is an unmodified copy from an official C2PA or Content Authenticity Initiative repository.

From https://github.com/contentauth/c2pa-rs/tree/f7f8d6884f09ce95b4a0fccf617463d7d5b639c5/sdk/tests/fixtures (repository licence: MIT or Apache-2.0):

| File | Used for |
|---|---|
| `C.jpg` | Intact credentials from a test signer that is not on the trust list |
| `CACA.jpg` | Intact credentials with an ingredient manifest |
| `E-sig-CA.jpg` | Broken claim signature |
| `cloud.jpg` | Link to a remote manifest, nothing embedded |
| `ocsp.jpg` | Photoshop file that records generative AI used in part |
| `no_manifest.jpg` | No Content Credentials |

From https://github.com/c2pa-org/public-testfiles/tree/22beccc075707475b038d8789d0136c009e43143/legacy/1.4/image/jpeg (licence: CC BY-SA 4.0):

| File | Used for |
|---|---|
| `adobe-20220124-E-dat-CA.jpg` | Image data that no longer matches the signed hash |

All other test images are made in memory by `tests/test_provenance.py`, signed where needed with a throwaway key created for that run.
