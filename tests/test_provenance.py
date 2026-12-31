import datetime
import io
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest
from c2pa import Builder, C2paSignerInfo, Context, Reader, Signer
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from artreal import provenance
from artreal.provenance import read_provenance

FIXTURES = Path(__file__).parent / "fixtures"
IPTC = "http://cv.iptc.org/newscodes/digitalsourcetype/"
WEBUI = "a red fox\nNegative prompt: blur\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 512x512"
COMFY = json.dumps({"3": {"class_type": "KSampler", "inputs": {"seed": 1}}})


def image(size=(96, 96), mode="RGB"):
    rng = np.random.default_rng(1)
    pixels = rng.integers(0, 256, (size[1], size[0], len(mode)), dtype=np.uint8)
    return Image.fromarray(pixels, mode)


def encode(fmt="PNG", img=None, **options):
    buffer = io.BytesIO()
    (img or image()).save(buffer, fmt, **options)
    return buffer.getvalue()


def read(data):
    img = Image.open(io.BytesIO(data))
    return read_provenance(data, Image.MIME[img.format], img)


def fixture(name):
    return read((FIXTURES / name).read_bytes())


def png_text(**fields):
    info = PngInfo()
    for key, value in fields.items():
        info.add_text(key, value)
    return encode(pnginfo=info)


def xmp(body, attributes=""):
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
        'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" '
        'xmlns:exif="http://ns.adobe.com/exif/1.0/" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        f'xmlns:dcterms="http://purl.org/dc/terms/" {attributes}>{body}'
        "</rdf:Description></rdf:RDF></x:xmpmeta>"
    ).encode()


def name(common):
    return x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "ArtReal Test"),
        x509.NameAttribute(NameOID.COMMON_NAME, common),
    ])


def certificate(subject, issuer, key, signing_key, is_ca):
    now = datetime.datetime.now(datetime.timezone.utc)
    day = datetime.timedelta(days=1)
    usage = dict.fromkeys([
        "content_commitment", "key_encipherment", "data_encipherment", "key_agreement",
        "encipher_only", "decipher_only",
    ], False)
    builder = (
        x509.CertificateBuilder()
        .subject_name(name(subject)).issuer_name(name(issuer))
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - day).not_valid_after(now + 30 * day)
        .add_extension(x509.BasicConstraints(is_ca, None), True)
        .add_extension(x509.KeyUsage(
            digital_signature=not is_ca, key_cert_sign=is_ca, crl_sign=is_ca, **usage), True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(signing_key.public_key()), False)
    )
    if not is_ca:
        builder = builder.add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), False)
    return builder.sign(signing_key, hashes.SHA256()).public_bytes(serialization.Encoding.PEM)


@pytest.fixture(scope="session")
def authority():
    root_key = ec.generate_private_key(ec.SECP256R1())
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    root = certificate("Root", "Root", root_key, root_key, True)
    leaf = certificate("Signer", "Root", leaf_key, root_key, False)
    private = leaf_key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    return {"root": root, "chain": leaf + root, "key": private}


@pytest.fixture
def trusted(authority, tmp_path, monkeypatch):
    for path in provenance.TRUST_DIR.glob("C2PA-*.txt"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with open(tmp_path / "C2PA-TRUST-LIST.txt", "ab") as f:
        f.write(b"\n" + authority["root"])
    monkeypatch.setattr(provenance, "TRUST_DIR", tmp_path)
    provenance.trust_context.cache_clear()
    yield
    provenance.trust_context.cache_clear()


def sign(authority, actions, ingredients=(), assertions=(), source=None):
    manifest = {
        "claim_generator_info": [{"name": "ArtReal tests", "version": "1"}],
        "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": actions}}, *assertions],
    }
    signer = Signer.from_info(
        C2paSignerInfo(b"es256", authority["chain"], authority["key"], None))
    output = io.BytesIO()
    with Builder(manifest) as builder:
        for description, data in ingredients:
            builder.add_ingredient(json.dumps(description), "image/png", io.BytesIO(data))
        builder.sign(signer, "image/png", io.BytesIO(source or encode()), output)
    return output.getvalue()


def action(kind, source_type=None):
    result = {"action": kind}
    if source_type:
        result["digitalSourceType"] = IPTC + source_type
    return result


def test_official_sample_statuses():
    expected = {
        "C.jpg": "untrusted", "CACA.jpg": "untrusted", "ocsp.jpg": "untrusted",
        "E-sig-CA.jpg": "invalid", "adobe-20220124-E-dat-CA.jpg": "invalid",
        "cloud.jpg": "unreadable", "no_manifest.jpg": "none",
    }
    found = {f: fixture(f)["content_credentials"]["status"] for f in expected}
    assert found == expected


def test_official_partial_ai_sample_does_not_declare_ai():
    credentials = fixture("ocsp.jpg")["content_credentials"]
    assert "compositeWithTrainedAlgorithmicMedia" in credentials["source_types"]
    assert credentials["declares_ai"] is False
    assert "in part" in credentials["detail"]
    assert credentials["issuer"] == "Adobe Inc."


def test_trusted_signer_declares_ai(authority, trusted):
    data = sign(authority, [action("c2pa.created", "trainedAlgorithmicMedia")])
    credentials = read(data)["content_credentials"]
    assert credentials["status"] == "valid"
    assert credentials["declares_ai"] is True
    assert credentials["declares_capture"] is False
    assert credentials["issuer"] == "ArtReal Test"
    assert credentials["generator"] == "ArtReal tests 1"
    assert credentials["source_types"] == ["trainedAlgorithmicMedia"]


def test_intermediate_certificate_on_the_list_is_enough(authority, tmp_path, monkeypatch):
    keys = [ec.generate_private_key(ec.SECP256R1()) for _ in range(3)]
    middle = certificate("Middle", "Top", keys[1], keys[0], True)
    leaf = certificate("Signer", "Middle", keys[2], keys[1], False)
    private = keys[2].private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    for path in provenance.TRUST_DIR.glob("C2PA-*.txt"):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    (tmp_path / "C2PA-TRUST-LIST.txt").write_bytes(middle)
    monkeypatch.setattr(provenance, "TRUST_DIR", tmp_path)
    provenance.trust_context.cache_clear()
    chain = {"chain": leaf + middle, "key": private}
    data = sign(chain, [action("c2pa.created", "digitalCreation")])
    assert read(data)["content_credentials"]["status"] == "valid"
    provenance.trust_context.cache_clear()


def test_same_file_is_untrusted_with_only_the_official_list(authority):
    data = sign(authority, [action("c2pa.created", "trainedAlgorithmicMedia")])
    credentials = read(data)["content_credentials"]
    assert credentials["status"] == "untrusted"
    assert credentials["declares_ai"] is True


def test_changed_pixels_are_invalid_and_declare_nothing(authority, trusted):
    data = bytearray(sign(authority, [action("c2pa.created", "trainedAlgorithmicMedia")]))
    data[data.rindex(b"IDAT") + 40] ^= 1
    credentials = read_provenance(bytes(data), "image/png", image())["content_credentials"]
    assert credentials["status"] == "invalid"
    assert credentials["declares_ai"] is False


def test_camera_capture(authority, trusted):
    data = sign(authority, [action("c2pa.created", "digitalCapture")])
    credentials = read(data)["content_credentials"]
    assert credentials["declares_capture"] is True
    assert credentials["declares_ai"] is False


@pytest.mark.parametrize("actions", [
    [action("c2pa.created", "compositeWithTrainedAlgorithmicMedia")],
    [action("c2pa.created", "digitalCreation"),
     action("c2pa.edited", "trainedAlgorithmicMedia")],
])
def test_partial_ai_is_worded_as_partial(authority, trusted, actions):
    credentials = read(sign(authority, actions))["content_credentials"]
    assert credentials["status"] == "valid"
    assert credentials["declares_ai"] is False
    assert "in part" in credentials["detail"]


def test_ai_ingredient_is_partial(authority, trusted):
    made = sign(authority, [action("c2pa.created", "trainedAlgorithmicMedia")])
    data = sign(
        authority, [action("c2pa.created", "digitalCreation")],
        ingredients=[({"title": "part.png", "relationship": "componentOf"}, made)])
    credentials = read(data)["content_credentials"]
    assert credentials["status"] == "valid"
    assert credentials["declares_ai"] is False
    assert "trainedAlgorithmicMedia" in credentials["source_types"]
    assert "in part" in credentials["detail"]


class Recorder(BaseHTTPRequestHandler):
    hits = []

    def do_GET(self):
        self.hits.append(self.path)
        self.send_response(404)
        self.end_headers()

    def log_message(self, *args):
        pass


def test_remote_manifest_is_never_requested():
    server = HTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/upload.c2pa"
    data = encode("JPEG", xmp=xmp("", f'dcterms:provenance="{url}"'))
    try:
        assert read(data)["content_credentials"]["status"] == "unreadable"
        assert Recorder.hits == []
        with pytest.raises(Exception):
            Reader("image/jpeg", io.BytesIO(data), context=Context())
        assert Recorder.hits == ["/upload.c2pa"]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("fields,tool", [
    ({"parameters": WEBUI}, "Stable Diffusion WebUI"),
    ({"parameters": '{"sui_image_params": {"prompt": "a fox"}}'}, "SwarmUI"),
    ({"prompt": COMFY}, "ComfyUI"),
    ({"workflow": '{"last_node_id": 9, "nodes": [], "links": []}'}, "ComfyUI"),
    ({"invokeai_metadata": '{"positive_prompt": "a fox"}'}, "InvokeAI"),
    ({"sd-metadata": '{"model": "stable diffusion"}'}, "InvokeAI"),
    ({"fooocus_scheme": "a1111"}, "Fooocus"),
    ({"Software": "NovelAI"}, "NovelAI"),
    ({"Software": "Draw Things"}, "Draw Things"),
])
def test_png_markers(fields, tool):
    markers = read(png_text(**fields))["ai_markers"]
    assert [m["tool"] for m in markers] == [tool]
    assert markers[0]["source"] == "PNG text"


@pytest.mark.parametrize("fields", [
    {"parameters": "f/8, tripod, two flashes"},
    {"prompt": "draw your favourite animal"},
    {"workflow": "sketch, ink, colour"},
    {"Software": "Adobe Photoshop 25.0"},
    {"Software": "Krita"},
])
def test_ordinary_text_is_not_a_marker(fields):
    assert read(png_text(**fields))["ai_markers"] == []


@pytest.mark.parametrize("encoding", ["utf-16-be", "utf-16-le"])
def test_webui_jpeg_comment(encoding):
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9286] = b"UNICODE\0" + WEBUI.encode(encoding)
    markers = read(encode("JPEG", exif=exif))["ai_markers"]
    assert markers[0]["tool"] == "Stable Diffusion WebUI"
    assert markers[0]["value"].startswith("a red fox")


def test_comfy_webp_is_not_reported_as_a_camera():
    exif = Image.Exif()
    exif[0x0110] = "prompt:" + COMFY
    result = read(encode("WEBP", exif=exif))
    assert [m["tool"] for m in result["ai_markers"]] == ["ComfyUI"]
    assert not [m for m in result["metadata"] if m["group"] == "Camera"]


def test_hidden_alpha_signature():
    pixels = np.asarray(image(mode="RGBA")).copy()
    pixels[..., 3] = 254
    bits = np.unpackbits(np.frombuffer(b"stealth_pngcomp", dtype=np.uint8))
    column = pixels[..., 3].T.reshape(-1)
    column[:120] |= bits
    pixels[..., 3] = column.reshape(96, 96).T
    markers = read(encode(img=Image.fromarray(pixels, "RGBA")))["ai_markers"]
    assert markers[0]["source"] == "Transparency channel"
    assert read(encode(img=image(mode="RGBA")))["ai_markers"] == []


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP", "TIFF", "PNG"])
def test_xmp_source_type(fmt):
    body = f"<Iptc4xmpExt:DigitalSourceType>{IPTC}trainedAlgorithmicMedia</Iptc4xmpExt:DigitalSourceType>"
    if fmt == "PNG":
        info = PngInfo()
        info.add_itxt("XML:com.adobe.xmp", xmp(body).decode())
        data = encode(pnginfo=info)
    elif fmt == "TIFF":
        data = encode(fmt, tiffinfo={700: xmp(body)})
    else:
        data = encode(fmt, xmp=xmp(body))
    markers = [m for m in read(data)["ai_markers"] if m["source"] == "XMP"]
    assert [m["value"] for m in markers] == ["trainedAlgorithmicMedia (created using generative AI)"]


def test_xmp_partial_and_named_system():
    attributes = (
        f'Iptc4xmpExt:DigitalSourceType="{IPTC}compositeWithTrainedAlgorithmicMedia" '
        'Iptc4xmpExt:AISystemUsed="Example Model" Iptc4xmpExt:AIPromptWriterName="Jane Owner" '
        'photoshop:Credit="Edited with Google AI"'
    )
    result = read(encode("JPEG", xmp=xmp("", attributes)))
    tools = [m["tool"] for m in result["ai_markers"]]
    assert tools == [None, "Example Model", "Google AI"]
    assert "edited using generative AI" in result["ai_markers"][0]["value"]
    assert "Jane" not in json.dumps(result)


def test_camera_details_without_private_values():
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x013B] = "Canon", "EOS R5", "Jane Owner"
    exif[0x8298] = "Copyright Jane Owner"
    details = exif.get_ifd(0x8769)
    details[0x829A], details[0x829D], details[0x8827] = 0.004, 2.8, 400
    details[0x9003], details[0xA434] = "2026:01:02 03:04:05", "RF50mm F1.2"
    details[0xA430], details[0xA431], details[0xA435] = "Jane Owner", "SER123456", "SER654321"
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2], gps[3], gps[4] = "N", (51.0, 30.0, 26.5), "W", (0.0, 7.0, 39.25)
    attributes = 'exif:GPSLatitude="51,30.44N" photoshop:Credit="Jane Owner"'
    result = read(encode("JPEG", exif=exif, dpi=(300, 300), xmp=xmp("", attributes)))
    values = {(m["group"], m["field"]): m["value"] for m in result["metadata"]}
    assert values[("Camera", "Model")] == "EOS R5"
    assert values[("Exposure", "Exposure time")] == "1/250 s"
    assert values[("Exposure", "Aperture")] == "f/2.8"
    assert values[("Resolution", "DPI")] == "300 x 300"
    assert values[("Location", "Location data")] == "Present in the file, not shown here"
    assert result["ai_markers"] == []
    text = json.dumps(result)
    for private in ("Jane", "SER123456", "SER654321", "26.5", "39.25", "30.44"):
        assert private not in text


def test_values_are_cut_and_home_folders_hidden():
    prompt = json.dumps({"1": {"class_type": "Load", "path": "C:\\Users\\jane\\a.png"}}) + "x" * 5000
    value = read(png_text(prompt=prompt))["ai_markers"][0]["value"]
    assert len(value) <= 200
    assert "jane" not in value


def test_missing_metadata_is_neutral():
    result = read(encode())
    assert result["has_metadata"] is False
    assert result["metadata"] == [] and result["ai_markers"] == []
    assert "says nothing about how the image was made" in result["summary"]


def test_unsupported_format_has_no_credentials():
    assert read(encode("BMP"))["content_credentials"]["status"] == "none"


def test_hostile_xmp():
    bomb = b'<!DOCTYPE a [<!ENTITY b "bbbb">]><a>&b;</a>'
    deep = b"<a>" * 130000 + b"</a>" * 130000
    for raw in (bomb, deep, b"<a", b"\xff\xfe\x00"):
        assert read(encode("WEBP", xmp=raw))["ai_markers"] == []


def test_large_text_is_handled_quickly():
    start = time.perf_counter()
    assert read(png_text(parameters="Steps: 1," * 100000))["ai_markers"] == []
    assert time.perf_counter() - start < 3


def test_damaged_files_never_raise():
    rng = random.Random(7)
    keys = {"content_credentials", "ai_markers", "metadata", "has_metadata", "summary"}
    for source in ("C.jpg", "ocsp.jpg", "cloud.jpg", "E-sig-CA.jpg"):
        original = (FIXTURES / source).read_bytes()
        for _ in range(40):
            data = bytearray(original[:rng.randrange(1, len(original) + 1)])
            for _ in range(rng.randrange(0, 60)):
                data[rng.randrange(min(len(data), 40000))] = rng.randrange(256)
            data = bytes(data)
            try:
                img = Image.open(io.BytesIO(data))
            except Exception:
                img = image()
            result = read_provenance(data, "image/jpeg", img)
            assert set(result) == keys
            assert result["content_credentials"]["status"] in {
                "none", "valid", "untrusted", "invalid", "unreadable"}
            json.dumps(result, allow_nan=False)


def test_parallel_reads_agree():
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(fixture, ["C.jpg", "ocsp.jpg"] * 8))
    assert results == results[:2] * 8
