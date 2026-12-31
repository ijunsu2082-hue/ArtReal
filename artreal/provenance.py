import io
import json
import re
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from c2pa import C2paError, Context, Reader
from PIL import ImageCms, IptcImagePlugin

TRUST_DIR = Path(__file__).resolve().parent / "trust"
TRUST_URI = "https://c2pa.org/conformance"
MAX_VALUE = 200
MAX_ITEMS = 20
MAX_XMP = 1_000_000
MAX_SEARCH = 100_000

EXIF_IFD = 0x8769
GPS_IFD = 0x8825
RDF_RESOURCE = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"

AI_WHOLE = "trainedAlgorithmicMedia"
CAPTURE = {"digitalCapture", "computationalCapture"}
AI_LABELS = {
    AI_WHOLE: "created using generative AI",
    "compositeWithTrainedAlgorithmicMedia": "edited using generative AI",
    "compositeSynthetic": "composite including generative AI elements",
}

AI_SOFTWARE = {
    "NovelAI": r"\bNovelAI\b",
    "InvokeAI": r"\bInvokeAI\b",
    "ComfyUI": r"\bComfyUI\b",
    "Fooocus": r"\bFooocus\b",
    "SwarmUI": r"\bSwarmUI\b",
    "Draw Things": r"^Draw Things\b",
    "Stable Diffusion": r"\bStable Diffusion\b",
    "Midjourney": r"\bMidjourney\b",
    "DALL-E": r"\bDALL[-·\u2022 ]?E\b",
}
INVOKE_FIELDS = {
    "invokeai_metadata", "invokeai_workflow", "invokeai_graph", "sd-metadata",
}
WEBUI_TEXT = re.compile(r"\bSteps: \d+,[^\n]{0,200}\bSampler: ")
GOOGLE_CREDIT = re.compile(r"^(Made|Edited) (with|by) Google AI$", re.I)
HOME_PATH = re.compile(r"([\\/](?:Users|home)[\\/]+)[^\\/\"']+", re.I)
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
KNOWN_PROFILE = re.compile(
    r"sRGB|Adobe ?RGB|Display P3|P3|ProPhoto|ROMM|Rec\.? ?\d+|BT\.? ?\d+|"
    r"Dot Gain|Gray Gamma|FOGRA|SWOP|GRACoL|Japan Color|eciRGB", re.I,
)
XMP_PLACES = {"GPSLatitude", "GPSLongitude", "City", "Country", "Location"}
IPTC_PLACES = {(2, 90), (2, 92), (2, 95), (2, 101)}


def safely(fallback, fn, *args):
    try:
        return fn(*args)
    except Exception:
        return fallback


def to_text(value):
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return str(value)


def clean(value):
    text = CONTROL.sub(" ", to_text(value)[:2000])
    return HOME_PATH.sub(r"\1...", text).strip()[:MAX_VALUE]


def unique(items):
    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return result[:MAX_ITEMS]


@lru_cache(maxsize=1)
def trust_context():
    anchors = [
        {
            "trust_kind": kind,
            "trust_uri": TRUST_URI,
            "trust_anchors": (TRUST_DIR / name).read_text(encoding="utf-8"),
        }
        for kind, name in [
            ("manifest", "C2PA-TRUST-LIST.txt"),
            ("tsa", "C2PA-TSA-TRUST-LIST.txt"),
        ]
    ]
    return Context.from_dict({
        "verify": {
            "verify_trust": True,
            "verify_timestamp_trust": True,
            "remote_manifest_fetch": False,
            "ocsp_fetch": False,
        },
        "core": {"allowed_network_hosts": [], "decode_identity_assertions": False},
        "trust": {"anchors": anchors},
    })


def empty_credentials(status, detail):
    return {
        "status": status,
        "declares_ai": False,
        "declares_capture": False,
        "issuer": None,
        "generator": None,
        "signed_at": None,
        "source_types": [],
        "actions": [],
        "detail": detail,
    }


def source_code(value):
    return clean(value).rstrip("/").split("/")[-1]


def nested_source_types(data):
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower().endswith("digitalsourcetype") and isinstance(value, str):
                yield source_code(value)
            else:
                yield from nested_source_types(value)
    elif isinstance(data, list):
        for item in data:
            yield from nested_source_types(item)


def manifest_actions(manifest):
    for assertion in manifest.get("assertions") or []:
        if assertion["label"].startswith("c2pa.actions"):
            yield from assertion["data"].get("actions") or []


def whole_image_types(manifest):
    for action in manifest_actions(manifest):
        if action.get("action") == "c2pa.created" and action.get("digitalSourceType"):
            yield source_code(action["digitalSourceType"])
    for assertion in manifest.get("assertions") or []:
        if not assertion["label"].startswith("c2pa.actions"):
            yield from nested_source_types(assertion.get("data"))


def reachable_manifests(store):
    manifests = store["manifests"]
    queue = [store["active_manifest"]]
    seen = []
    while queue:
        label = queue.pop(0)
        if label in seen or label not in manifests:
            continue
        seen.append(label)
        for ingredient in manifests[label].get("ingredients") or []:
            queue.append(ingredient.get("active_manifest"))
    return [manifests[label] for label in seen]


def generator_name(manifest):
    info = manifest.get("claim_generator_info") or []
    if info and info[0].get("name"):
        return clean(f"{info[0]['name']} {info[0].get('version') or ''}")
    name = manifest.get("claim_generator")
    return clean(name) if name else None


def invalid_detail(codes):
    if any("hash" in c.lower() for c in codes):
        return (
            "This file has Content Credentials, but it no longer matches what was signed. "
            "Ordinary editing or resizing can cause this, so the credentials cannot be relied on."
        )
    if "signingCredential.expired" in codes:
        return (
            "This file has Content Credentials, but the signing certificate has expired and "
            "the signature could not be confirmed. This does not mean the image was altered."
        )
    if any(c.startswith("claimSignature") for c in codes):
        return (
            "This file has Content Credentials, but the signature does not check out, "
            "so the credentials cannot be relied on."
        )
    return (
        "This file has Content Credentials, but they failed a validation check, "
        "so they cannot be relied on."
    )


def status_detail(status, codes):
    if status == "valid":
        return "The Content Credentials are intact and the signer is on the official C2PA trust list."
    if status == "untrusted":
        return (
            "The Content Credentials are intact, but the signer is not on the official C2PA "
            "trust list, so ArtReal cannot confirm who made them."
        )
    return invalid_detail(codes)


def claim_detail(declares_ai, ai_part, declares_capture, earlier_capture):
    if declares_ai:
        return " They state that the image was created with generative AI."
    if ai_part:
        return (
            " They state that generative AI was used in part, for an edit, an included element "
            "or an earlier version. This does not mean the whole image is AI-generated."
        )
    if declares_capture:
        return " They state that the image was captured with a camera."
    if earlier_capture:
        return " They state that an earlier version or included element was captured with a camera."
    return ""


def describe_store(store, state, results):
    manifests = reachable_manifests(store)
    active, others = manifests[0], manifests[1:]
    checks = (results or {}).get("activeManifest") or {}
    failures = [c["code"] for c in checks.get("failure") or []]
    passed = [c["code"] for c in checks.get("success") or []]
    status = {"Trusted": "valid", "Valid": "untrusted"}.get(state, "invalid")

    whole = set(whole_image_types(active))
    source_types = unique(t for m in manifests for t in nested_source_types(m))
    earlier = {t for m in others for t in whole_image_types(m)}
    disclosed = any(
        a["label"].startswith("c2pa.ai-disclosure")
        for m in manifests for a in m.get("assertions") or []
    )
    usable = status != "invalid"
    declares_ai = usable and AI_WHOLE in whole
    declares_capture = usable and bool(whole & CAPTURE)
    ai_part = usable and (disclosed or bool(set(AI_LABELS) & set(source_types)))
    detail = status_detail(status, failures)
    detail += claim_detail(declares_ai, ai_part, declares_capture, usable and bool(earlier & CAPTURE))

    signature = active.get("signature_info") or {}
    signed = "claimSignature.validated" in passed
    issuer = signature.get("issuer") or signature.get("common_name")
    result = empty_credentials(status, detail)
    result.update({
        "declares_ai": declares_ai,
        "declares_capture": declares_capture,
        "issuer": clean(issuer) if signed and issuer else None,
        "generator": generator_name(active),
        "signed_at": clean(signature["time"]) if signed and signature.get("time") else None,
        "source_types": source_types,
        "actions": unique(clean(a["action"]) for a in manifest_actions(active)),
    })
    return result


def load_store(data, mime):
    with Reader(mime, io.BytesIO(data), context=trust_context()) as reader:
        return json.loads(reader.json()), reader.get_validation_state(), reader.get_validation_results()


def read_credentials(data, mime):
    try:
        return describe_store(*load_store(data, mime))
    except (C2paError.ManifestNotFound, C2paError.NotSupported):
        return empty_credentials("none", "No Content Credentials were found in this file.")
    except Exception as error:
        if str(error).startswith("Remote"):
            return empty_credentials(
                "unreadable",
                "This file points to Content Credentials stored on another website. ArtReal does "
                "not contact other sites about an upload, so they were not checked.",
            )
        return empty_credentials(
            "unreadable",
            "This file contains Content Credentials data that could not be read.",
        )


def marker(source, field, value, tool):
    return {"source": source, "field": field, "value": clean(value), "tool": tool}


def software_tool(value):
    for tool, pattern in AI_SOFTWARE.items():
        if re.search(pattern, value, re.I):
            return tool
    return None


def software_markers(source, field, value):
    text = clean(value)
    tool = software_tool(text)
    return [marker(source, field, text, tool)] if tool else []


def parameter_tool(text):
    text = text[:MAX_SEARCH]
    if '"sui_image_params"' in text:
        return "SwarmUI"
    if WEBUI_TEXT.search(text):
        return "Fooocus" if "Version: Fooocus" in text else "Stable Diffusion WebUI"
    return None


def comfy_text(field, text):
    text = text.lstrip()
    if not text.startswith("{"):
        return False
    if field == "prompt":
        return '"class_type"' in text
    return field == "workflow" and '"nodes"' in text and '"links"' in text


def field_tool(field, text):
    if comfy_text(field, text):
        return "ComfyUI"
    if field in INVOKE_FIELDS and text.lstrip().startswith("{"):
        return "InvokeAI"
    if field == "fooocus_scheme":
        return "Fooocus"
    if field in {"parameters", "comment", "UserComment"}:
        return parameter_tool(text)
    if field == "Software":
        return software_tool(clean(text))
    return None


def text_markers(img):
    source = "PNG text" if img.format == "PNG" else "File comment"
    for field, value in img.info.items():
        if not isinstance(field, str) or not isinstance(value, (str, bytes)):
            continue
        text = to_text(value)
        tool = field_tool(field, text)
        if tool:
            yield marker(source, field, text, tool)


def decode_comment(raw):
    if isinstance(raw, str):
        return raw
    code, body = raw[:8], raw[8:]
    if code == b"UNICODE\0":
        big = body[::2].count(0) >= body[1::2].count(0)
        return body.decode("utf-16-be" if big else "utf-16-le", "replace")
    if code in (b"ASCII\0\0\0", b"\0" * 8):
        return body.decode("utf-8", "replace")
    return raw.decode("utf-8", "replace")


def comfy_exif(value):
    field, _, text = to_text(value).partition(":")
    return (field, text) if comfy_text(field, text) else None


def exif_markers(exif, details):
    for tag in (0x0110, 0x010F, 0x010E):
        found = comfy_exif(exif.get(tag) or "")
        if found:
            yield marker("EXIF", found[0], found[1], "ComfyUI")
    yield from software_markers("EXIF", "Software", exif.get(0x0131) or "")
    comment = decode_comment(details.get(0x9286) or exif.get(0x9286) or "")
    tool = field_tool("UserComment", comment)
    if tool:
        yield marker("EXIF", "UserComment", comment, tool)


def hidden_markers(img):
    if "A" not in img.getbands():
        return []
    columns = -(-120 // img.height)
    alpha = np.asarray(img.getchannel("A").crop((0, 0, columns, img.height)), dtype=np.uint8)
    signature = np.packbits(alpha.T.reshape(-1)[:120] & 1).tobytes()
    if signature not in (b"stealth_pngcomp", b"stealth_pnginfo"):
        return []
    return [marker(
        "Transparency channel", "Hidden generation data", signature.decode(),
        "NovelAI or a Stable Diffusion tool",
    )]


def xmp_fields(img):
    raw = img.info.get("xmp") or img.info.get("XML:com.adobe.xmp") or b""
    raw = raw.encode("utf-8") if isinstance(raw, str) else raw
    raw = raw.strip(b"\0 \r\n\t")
    if not raw or len(raw) > MAX_XMP or b"<!" in raw.replace(b"\0", b""):
        return []
    fields = []
    for element in ElementTree.fromstring(raw).iter():
        pairs = [*element.attrib.items(), (element.tag, element.get(RDF_RESOURCE) or element.text or "")]
        fields += [(name.split("}")[-1], value.strip()) for name, value in pairs]
    return fields


def source_type_marker(value):
    code = source_code(value)
    if code not in AI_LABELS:
        return []
    return [marker("XMP", "DigitalSourceType", f"{code} ({AI_LABELS[code]})", None)]


def credit_markers(source, value):
    text = clean(value)
    return [marker(source, "Credit", text, "Google AI")] if GOOGLE_CREDIT.match(text) else []


def xmp_markers(fields):
    for name, value in fields:
        if name == "DigitalSourceType":
            yield from source_type_marker(value)
        elif name == "AISystemUsed" and value:
            yield marker("XMP", name, value, clean(value))
        elif name == "AIPromptInformation" and value:
            yield marker("XMP", name, value, None)
        elif name == "CreatorTool":
            yield from software_markers("XMP", name, value)
        elif name == "Credit":
            yield from credit_markers("XMP", value)


def iptc_text(iptc, key):
    value = iptc.get(key) or ""
    return value[0] if isinstance(value, list) else value


def iptc_markers(iptc):
    yield from software_markers("IPTC", "OriginatingProgram", iptc_text(iptc, (2, 65)))
    yield from credit_markers("IPTC", iptc_text(iptc, (2, 110)))


def number(value):
    value = value[0] if isinstance(value, (tuple, list)) else value
    return f"{float(value):.4g}"


def shutter(value):
    seconds = float(value)
    return f"1/{round(1 / seconds)} s" if 0 < seconds < 0.5 else f"{seconds:.4g} s"


def camera_entries(exif, details):
    for tag, field in ((0x010F, "Make"), (0x0110, "Model")):
        if exif.get(tag) and not comfy_exif(exif[tag]):
            yield "Camera", field, clean(exif[tag])
    if details.get(0xA434):
        yield "Lens", "Model", clean(details[0xA434])
    formats = [
        (0x829A, "Exposure time", shutter),
        (0x829D, "Aperture", lambda v: "f/" + number(v)),
        (0x8827, "ISO", number),
        (0x920A, "Focal length", lambda v: number(v) + " mm"),
    ]
    for tag, field, fmt in formats:
        text = safely("", fmt, details[tag]) if details.get(tag) else ""
        if text and "nan" not in text and "inf" not in text:
            yield "Exposure", field, text
    if details.get(0x9003):
        yield "Date", "Date taken", clean(details[0x9003])


def software_entries(exif, fields, iptc):
    values = [exif.get(0x0131), iptc_text(iptc, (2, 65))]
    values += [value for name, value in fields if name == "CreatorTool"]
    for text in unique(clean(v) for v in values if v):
        yield "Software", "Software", text


def profile_name(icc):
    name = clean(ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))))
    return name if KNOWN_PROFILE.search(name) else "Custom profile"


def file_entries(img):
    if img.info.get("icc_profile"):
        name = safely("Unreadable profile", profile_name, img.info["icc_profile"])
        yield "Colour", "Colour profile", name
    dpi = img.info.get("dpi")
    if dpi and min(dpi) > 1:
        yield "Resolution", "DPI", f"{float(dpi[0]):.0f} x {float(dpi[1]):.0f}"


def has_location(exif, fields, iptc):
    named = any(name in XMP_PLACES and value for name, value in fields)
    return named or bool({2, 4} & set(exif.get_ifd(GPS_IFD))) or bool(IPTC_PLACES & set(iptc))


def location_entries(exif, fields, iptc):
    if has_location(exif, fields, iptc):
        yield "Location", "Location data", "Present in the file, not shown here"


def source_entries(fields):
    for name, value in fields:
        code = source_code(value)
        if name == "DigitalSourceType" and code and code not in AI_LABELS:
            yield "Origin", "Digital source type", code


def collect(fn, *args):
    return safely([], lambda: list(fn(*args)))


def read_file_details(img):
    if img.format == "PNG":
        safely(None, img.load)
    exif = safely({}, img.getexif)
    details = safely({}, lambda: exif.get_ifd(EXIF_IFD))
    fields = safely([], xmp_fields, img)
    iptc = safely(None, IptcImagePlugin.getiptcinfo, img) or {}
    markers = (
        collect(text_markers, img)
        + collect(exif_markers, exif, details)
        + collect(xmp_markers, fields)
        + collect(iptc_markers, iptc)
        + collect(hidden_markers, img)
    )
    entries = (
        collect(camera_entries, exif, details)
        + collect(software_entries, exif, fields, iptc)
        + collect(source_entries, fields)
        + collect(file_entries, img)
        + collect(location_entries, exif, fields, iptc)
    )
    metadata = [{"group": g, "field": f, "value": v} for g, f, v in unique(entries) if v]
    return unique(markers), metadata


def summarise(credentials, markers, metadata):
    parts = []
    if credentials["status"] != "none":
        parts.append(credentials["detail"])
    if markers:
        parts.append(
            "The file contains unsigned text associated with AI image tools. "
            "Anyone can add, copy or remove such text, so it is not proof."
        )
    if any(m["group"] in {"Camera", "Lens", "Exposure", "Origin"} for m in metadata):
        parts.append("The file includes unsigned camera or origin details, which can also be edited.")
    if not parts:
        parts.append(
            "No origin information was found in this file. This is common, because many apps and "
            "websites remove it, and it says nothing about how the image was made."
        )
    return " ".join(parts)


def read_provenance(data, mime, img):
    credentials = read_credentials(data, mime)
    markers, metadata = safely(([], []), read_file_details, img)
    return {
        "content_credentials": credentials,
        "ai_markers": markers,
        "metadata": metadata,
        "has_metadata": bool(metadata),
        "summary": summarise(credentials, markers, metadata),
    }
