import io
from dataclasses import dataclass

import numpy as np
import pillow_heif
from PIL import Image, ImageCms

pillow_heif.register_heif_opener()

MAX_BYTES = 25 * 1024 * 1024
MAX_PIXELS = 80_000_000
MIN_SIDE = 64
MAX_ASPECT = 100

HEIF_BRANDS = {
    b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis",
    b"mif1", b"msf1", b"avif", b"avis",
}
SIGNATURES = [
    (b"\x89PNG\r\n\x1a\n", ["PNG"]),
    (b"\xff\xd8\xff", ["JPEG"]),
    (b"GIF87a", ["GIF"]),
    (b"GIF89a", ["GIF"]),
    (b"II*\x00", ["TIFF"]),
    (b"MM\x00*", ["TIFF"]),
    (b"II+\x00", ["TIFF"]),
    (b"MM\x00+", ["TIFF"]),
    (b"BM", ["BMP"]),
]
FORMAT_NAMES = {"MPO": "JPEG"}
MIME_TYPES = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "GIF": "image/gif",
    "AVIF": "image/avif",
}
FULL_SCALES = {"I": [65535], "F": [1, 255, 65535]}
TRANSPOSES = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


class Rejected(Exception):
    def __init__(self, status, code, message):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message


@dataclass
class Decoded:
    original: Image.Image
    rgb: Image.Image
    format: str
    mime: str


def corrupt():
    return Rejected(
        422, "corrupt_image",
        "This image could not be read. The file may be damaged, incomplete or saved in an unusual variant.",
    )


def candidate_formats(data):
    for magic, formats in SIGNATURES:
        if data.startswith(magic):
            return formats
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ["WEBP"]
    if data[4:8] == b"ftyp" and data[8:12] in HEIF_BRANDS:
        return ["AVIF", "HEIF"]
    raise Rejected(
        415, "unsupported_format",
        "This file is not a supported image. Use PNG, JPEG, WebP, BMP, TIFF, GIF, HEIC or AVIF.",
    )


def check_bytes(data):
    if not data:
        raise Rejected(400, "empty_file", "No image was received.")
    if len(data) > MAX_BYTES:
        raise Rejected(413, "too_large", "This file is larger than 25 MB.")


def check_dimensions(width, height):
    short, long = sorted((width, height))
    if width * height > MAX_PIXELS:
        raise Rejected(413, "too_many_pixels", "This image has more than 80 megapixels.")
    if short < MIN_SIDE:
        raise Rejected(422, "too_small", "This image is too small. Its short side must be at least 64 pixels.")
    if long > short * MAX_ASPECT:
        raise Rejected(
            422, "too_small",
            "This image is too narrow. Its long side is more than 100 times its short side.",
        )


def open_image(data):
    formats = candidate_formats(data)
    try:
        return Image.open(io.BytesIO(data), formats=formats)
    except Image.DecompressionBombError:
        raise Rejected(413, "too_many_pixels", "This image has more than 80 megapixels.") from None
    except Exception:
        raise corrupt() from None


def high_depth_to_rgb(img):
    pixels = np.nan_to_num(np.asarray(img, dtype=np.float32))
    peak = float(pixels.max())
    scales = FULL_SCALES.get(img.mode, [65535])
    full = next((s for s in scales if peak <= s), peak)
    scaled = np.clip(pixels * (255.0 / full), 0, 255).astype(np.uint8)
    return Image.fromarray(scaled).convert("RGB")


def cmyk_to_rgb(img):
    icc = img.info.get("icc_profile")
    if icc:
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            target = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(img, source, target, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass
    return img.convert("RGB")


def flatten(img):
    rgba = img.convert("RGBA")
    page = Image.new("RGB", img.size, "white")
    page.paste(rgba, mask=rgba.getchannel("A"))
    return page


def to_rgb(img):
    if img.mode.startswith(("I", "F")):
        return high_depth_to_rgb(img)
    if img.mode == "CMYK":
        return cmyk_to_rgb(img)
    if img.has_transparency_data:
        return flatten(img)
    return img.convert("RGB")


def read_orientation(img):
    try:
        return img.getexif().get(0x0112, 1)
    except Exception:
        return 1


def orient(rgb, orientation):
    method = TRANSPOSES.get(orientation)
    return rgb if method is None else rgb.transpose(method)


def decode(data):
    check_bytes(data)
    img = open_image(data)
    check_dimensions(*img.size)
    try:
        img.load()
        rgb = orient(to_rgb(img), read_orientation(img))
    except MemoryError:
        raise
    except Exception:
        raise corrupt() from None
    name = FORMAT_NAMES.get(img.format, img.format)
    mime = MIME_TYPES.get(name) or img.get_format_mimetype()
    return Decoded(img, rgb, name, mime)
