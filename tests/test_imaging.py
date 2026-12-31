import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image, ImageCms

from artreal import imaging
from artreal.imaging import MAX_BYTES, Rejected, decode

FORMATS = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
    "GIF": "image/gif",
    "HEIF": "image/heic",
    "AVIF": "image/avif",
}


def noise(width=300, height=200):
    pixels = np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def encode(img, fmt, **options):
    buf = io.BytesIO()
    img.save(buf, fmt, **options)
    return buf.getvalue()


def png_chunk(kind, body):
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def png_claiming(width, height):
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", zlib.compress(b"\0")) + png_chunk(b"IEND", b"")
    )


def rejection(data):
    with pytest.raises(Rejected) as caught:
        decode(data)
    return caught.value.status, caught.value.code


@pytest.mark.parametrize("fmt", FORMATS)
def test_supported_formats(fmt):
    image = decode(encode(noise(), fmt))
    assert (image.format, image.mime) == (fmt, FORMATS[fmt])
    assert (image.rgb.mode, image.rgb.size) == ("RGB", (300, 200))


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("part", [0.1, 0.5, 0.9])
def test_truncated_files(fmt, part):
    data = encode(noise(), fmt)
    assert rejection(data[: int(len(data) * part)]) == (422, "corrupt_image")


def test_multi_picture_jpeg_is_reported_as_jpeg():
    data = encode(noise(), "MPO", save_all=True, append_images=[noise()])
    image = decode(data)
    assert (image.format, image.mime) == ("JPEG", "image/jpeg")


def test_first_frame_is_used():
    red, blue = (Image.new("RGB", (80, 80), c) for c in ("red", "blue"))
    data = encode(red, "GIF", save_all=True, append_images=[blue])
    assert decode(data).rgb.getpixel((5, 5)) == (255, 0, 0)


@pytest.mark.parametrize("data", [b"hello there, not an image", b"%PDF-1.7 abc", b"<svg></svg>", b"\0" * 64])
def test_unsupported(data):
    assert rejection(data) == (415, "unsupported_format")


def test_empty_and_oversized_bytes():
    assert rejection(b"") == (400, "empty_file")
    assert rejection(b"\0" * (MAX_BYTES + 1)) == (413, "too_large")


@pytest.mark.parametrize("size", [(9000, 9000), (60000, 60000)])
def test_pixel_limit_is_checked_before_decoding(size, monkeypatch):
    monkeypatch.setattr(imaging, "to_rgb", lambda img: pytest.fail("decoded"))
    assert rejection(png_claiming(*size)) == (413, "too_many_pixels")


def test_side_limits():
    assert rejection(encode(noise(63, 300), "PNG")) == (422, "too_small")
    assert rejection(encode(noise(64, 6401), "PNG")) == (422, "too_small")
    assert decode(encode(noise(64, 64), "PNG")).rgb.size == (64, 64)


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP", "TIFF", "AVIF", "HEIF"])
def test_orientation(fmt):
    img = Image.new("RGB", (300, 200), "white")
    img.paste("black", (0, 0, 150, 200))
    exif = Image.Exif()
    exif[0x0112] = 6
    rgb = decode(encode(img, fmt, exif=exif.tobytes())).rgb
    assert rgb.size == (200, 300)
    assert rgb.getpixel((100, 50))[0] < 20 and rgb.getpixel((100, 250))[0] > 235


@pytest.mark.parametrize("mode", ["RGBA", "LA"])
def test_transparency_becomes_white(mode):
    img = Image.new("RGBA", (80, 80), (0, 0, 0, 0)).convert(mode)
    assert decode(encode(img, "PNG")).rgb.getpixel((0, 0)) == (255, 255, 255)


def test_palette_transparency_becomes_white():
    img = Image.new("P", (80, 80), 0)
    img.putpalette([10, 20, 30, 200, 100, 50])
    img.paste(1, (40, 0, 80, 80))
    rgb = decode(encode(img, "PNG", transparency=0)).rgb
    assert rgb.getpixel((0, 0)) == (255, 255, 255)
    assert rgb.getpixel((60, 0)) == (200, 100, 50)


def test_grayscale_and_one_bit():
    assert decode(encode(Image.new("L", (80, 80), 90), "PNG")).rgb.getpixel((0, 0)) == (90, 90, 90)
    assert decode(encode(Image.new("1", (80, 80), 1), "PNG")).rgb.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("kind,value,fmt", [
    ("uint16", 32768, "PNG"), ("uint16", 32768, "TIFF"), ("int32", 32768, "TIFF"),
    ("float32", 0.5, "TIFF"), ("float32", 128, "TIFF"), ("float32", 32768, "TIFF"),
])
def test_high_bit_depth(kind, value, fmt):
    img = Image.fromarray(np.full((80, 80), value, dtype=kind))
    assert decode(encode(img, fmt)).rgb.getpixel((0, 0))[0] in (127, 128)


def test_dark_16_bit_image_stays_dark():
    img = Image.fromarray(np.full((80, 80), 200, dtype="uint16"))
    assert decode(encode(img, "PNG")).rgb.getpixel((0, 0)) == (0, 0, 0)


@pytest.mark.parametrize("fmt", ["JPEG", "TIFF"])
def test_cmyk(fmt):
    img = Image.new("CMYK", (80, 80), (0, 255, 255, 0))
    r, g, b = decode(encode(img, fmt)).rgb.getpixel((0, 0))
    assert r > 240 and g < 15 and b < 15


def test_mismatched_cmyk_profile_falls_back():
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img = Image.new("CMYK", (80, 80), (0, 255, 255, 0))
    r, g, _ = decode(encode(img, "JPEG", icc_profile=profile)).rgb.getpixel((0, 0))
    assert r > 240 and g < 15
