"""Comparing two renders of the same frame.

Renders of one scene on different hardware are not bit-identical (Cycles noise, GPU vs CPU
floating point), so frames are compared by their mean absolute difference: an honest re-render
stays well below the tolerance, a fake or wrong frame (other scene, black, noise) is far above it.
"""

from __future__ import annotations

import io
import math
import struct
import zlib

TOLERANCE = 0.02  # mean absolute difference, share of the full 0..255 range
EXR_MAGIC = b"\x76\x2f\x31\x01"
_EXR_PIXEL_SIZES = {0: 4, 1: 2, 2: 4}  # UINT=0, HALF=1, FLOAT=2
_EXR_SCANLINE_LINES = {0: 1, 2: 1, 3: 16}  # NO_COMPRESSION, ZIPS, ZIP


def _read_cstr(buf: bytes, offset: int) -> tuple[str, int]:
    end = buf.index(b"\x00", offset)
    return buf[offset:end].decode("ascii", errors="replace"), end + 1


def _parse_exr_channels(raw: bytes) -> list[tuple[str, int]]:
    channels: list[tuple[str, int]] = []
    pos = 0
    while pos < len(raw) and raw[pos] != 0:
        name, pos = _read_cstr(raw, pos)
        pixel_type = struct.unpack_from("<i", raw, pos)[0]
        pos += 16  # pixel_type(4) + pLinear(1) + reserved(3) + xSampling(4) + ySampling(4)
        channels.append((name, pixel_type))
    return channels


def _parse_exr_header(data: bytes) -> tuple[int, int, int, list[tuple[str, int]], int]:
    if len(data) < 8 or data[:4] != EXR_MAGIC:
        raise ValueError("not a valid OpenEXR file")
    pos = 8
    width = height = compression = 0
    channels: list[tuple[str, int]] = []
    while pos < len(data) and data[pos] != 0:
        attr_name, pos = _read_cstr(data, pos)
        _attr_type, pos = _read_cstr(data, pos)
        size = struct.unpack_from("<i", data, pos)[0]
        pos += 4
        val = data[pos : pos + size]
        pos += size
        if attr_name == "channels":
            channels = _parse_exr_channels(val)
        elif attr_name == "dataWindow" and size == 16:
            x0, y0, x1, y1 = struct.unpack("<4i", val)
            width, height = x1 - x0 + 1, y1 - y0 + 1
        elif attr_name == "compression" and size == 1:
            compression = val[0]
    if width <= 0 or height <= 0 or not channels:
        raise ValueError("incomplete OpenEXR header")
    if compression not in _EXR_SCANLINE_LINES:
        raise ValueError(f"unsupported OpenEXR compression mode {compression}")
    return width, height, compression, channels, pos + 1


def _exr_zip_unpredict(raw: bytes) -> bytes:
    """Undo OpenEXR ZIP/ZIPS predictor + byte interleaving."""
    buf = bytearray(raw)
    for i in range(1, len(buf)):
        buf[i] = (buf[i - 1] + buf[i] - 128) & 0xFF
    half = (len(buf) + 1) // 2
    out = bytearray(len(buf))
    out[0::2] = buf[:half]
    out[1::2] = buf[half:]
    return bytes(out)


def _decode_exr_scanline(block: bytes, width: int, channels: list[tuple[str, int]]) -> list[float]:
    values: list[float] = []
    pos = 0
    for _name, ptype in channels:
        if ptype == 1:  # HALF (float16)
            vals = struct.unpack_from(f"<{width}e", block, pos)
            pos += width * 2
        elif ptype == 2:  # FLOAT (float32)
            vals = struct.unpack_from(f"<{width}f", block, pos)
            pos += width * 4
        elif ptype == 0:  # UINT
            vals = tuple(v / 4294967295.0 for v in struct.unpack_from(f"<{width}I", block, pos))
            pos += width * 4
        else:
            raise ValueError(f"unsupported EXR pixel type {ptype}")
        values.extend(float(v) if math.isfinite(v) else 0.0 for v in vals)
    return values


def decode_exr_floats(data: bytes) -> tuple[int, int, list[str], list[float]]:
    """Decode single-part scanline OpenEXR (NO_COMPRESSION/ZIPS/ZIP) into flat float values."""
    width, height, compression, channels, pos = _parse_exr_header(data)
    lines_per_block = _EXR_SCANLINE_LINES[compression]
    num_blocks = (height + lines_per_block - 1) // lines_per_block
    offsets = struct.unpack_from(f"<{num_blocks}Q", data, pos)
    stride = sum(_EXR_PIXEL_SIZES[pt] for _, pt in channels) * width
    pixels: list[float] = []
    for offset in offsets:
        _y, packed_size = struct.unpack_from("<ii", data, offset)
        chunk = data[offset + 8 : offset + 8 + packed_size]
        if compression in (2, 3):
            chunk = _exr_zip_unpredict(zlib.decompress(chunk))
        row_count = len(chunk) // stride
        for r in range(row_count):
            pixels.extend(_decode_exr_scanline(chunk[r * stride : (r + 1) * stride], width, channels))
    return width, height, [name for name, _ in channels], pixels


def mean_exr_difference(first: bytes, second: bytes) -> float:
    """Mean log-tone-mapped absolute difference across HDR float channels (0 identical, 1.0 mismatch)."""
    w1, h1, ch1, px1 = decode_exr_floats(first)
    w2, h2, ch2, px2 = decode_exr_floats(second)
    if (w1, h1) != (w2, h2) or ch1 != ch2 or len(px1) != len(px2) or not px1:
        return 1.0
    total = 0.0
    for a, b in zip(px1, px2, strict=True):
        ta = math.log1p(max(a, 0.0))
        tb = math.log1p(max(b, 0.0))
        total += abs(ta - tb)
    return min(1.0, total / len(px1))


def mean_difference(first: bytes, second: bytes) -> float:
    """0 (identical) .. 1 (inverted); 1.0 as well when the sizes differ. Supports PNG/JPEG and OpenEXR."""
    if first[:4] == EXR_MAGIC or second[:4] == EXR_MAGIC:
        return mean_exr_difference(first, second)
    from PIL import Image, ImageChops, ImageStat

    with Image.open(io.BytesIO(first)) as a, Image.open(io.BytesIO(second)) as b:
        a, b = a.convert("RGB"), b.convert("RGB")
        if a.size != b.size:
            return 1.0
        channels = ImageStat.Stat(ImageChops.difference(a, b)).mean
    return sum(channels) / len(channels) / 255.0


def disagreement(first: bytes, second: bytes, tolerance: float = TOLERANCE) -> str | None:
    difference = mean_difference(first, second)
    if difference <= tolerance:
        return None
    return f"frames differ by {difference:.1%} (tolerance {tolerance:.0%})"


MAX_FRAME_BYTES = 64 * 1024 * 1024


def compare_stored_frames(storage, original_key: str, check_key: str, tolerance: float = TOLERANCE) -> str | None:
    """``Workload.compare`` for an image both nodes wrote: None when they agree, else what differs.
    A missing or oversized file raises (the verdict is then inconclusive)."""
    difference = disagreement(
        storage.read(original_key, MAX_FRAME_BYTES), storage.read(check_key, MAX_FRAME_BYTES), tolerance
    )
    return f"{original_key.rsplit('/', 1)[-1]}: {difference}" if difference else None
