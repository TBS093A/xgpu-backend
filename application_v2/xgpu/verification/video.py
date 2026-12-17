"""Video result verification using sampled frame perceptual hashes (dHash) and luminance SSIM.

Hardware (NVENC) vs software (libx264/libx265) encodes of the same frame sequence are not
bit-identical, so we sample decoded frames via ffmpeg (when available) and check both 64-bit
perceptual dHash Hamming distance and global luminance SSIM. When ffmpeg is not installed on
the control-plane host, we fall back to MP4 container structure + normalized payload digest.
"""

from __future__ import annotations

import hashlib
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

MAX_VIDEO_BYTES = 256 * 1024 * 1024
DEFAULT_MIN_SSIM = 0.88
DEFAULT_MAX_HAMMING = 14
_SSIM_C1 = (0.01 * 255.0) ** 2
_SSIM_C2 = (0.03 * 255.0) ** 2


def dhash64(image: Image.Image) -> int:
    """64-bit difference hash (9x8 grayscale horizontal gradients)."""
    pixels = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR).tobytes()
    bits = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[offset + col] < pixels[offset + col + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def frame_ssim(first: Image.Image, second: Image.Image) -> float:
    """Luminance SSIM in [-1, 1] on 64x64 normalized thumbnails (pure Python/Pillow)."""
    a = first.convert("L").resize((64, 64), Image.Resampling.BILINEAR).tobytes()
    b = second.convert("L").resize((64, 64), Image.Resampling.BILINEAR).tobytes()
    n = len(a)
    mean_a = sum(a) / n
    mean_b = sum(b) / n
    var_a = sum((x - mean_a) ** 2 for x in a) / n
    var_b = sum((y - mean_b) ** 2 for y in b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True)) / n
    num = (2.0 * mean_a * mean_b + _SSIM_C1) * (2.0 * cov + _SSIM_C2)
    den = (mean_a**2 + mean_b**2 + _SSIM_C1) * (var_a + var_b + _SSIM_C2)
    return num / den if den else 1.0


def extract_video_frames(video_bytes: bytes, max_frames: int = 5) -> list[Image.Image]:
    """Decode up to ``max_frames`` frames from an MP4 byte stream via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    with tempfile.TemporaryDirectory(prefix="xgpu-verify-vid-") as tmp:
        src = Path(tmp) / "clip.mp4"
        src.write_bytes(video_bytes)
        out_pattern = str(Path(tmp) / "frame_%03d.png")
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(src), "-frames:v", str(max_frames), out_pattern],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg could not decode video: {proc.stderr.decode('utf-8', errors='replace')[:200]}")
        frames: list[Image.Image] = []
        for path in sorted(Path(tmp).glob("frame_*.png")):
            with Image.open(path) as img:
                frames.append(img.convert("RGB").copy())
        return frames


def compare_frame_sequences(
    frames_a: list[Image.Image],
    frames_b: list[Image.Image],
    *,
    min_ssim: float = DEFAULT_MIN_SSIM,
    max_hamming: int = DEFAULT_MAX_HAMMING,
) -> str | None:
    """Compare two decoded frame lists using perceptual dHash + luminance SSIM."""
    if not frames_a or not frames_b:
        return "video produced no decodable frames"
    if len(frames_a) != len(frames_b):
        return f"video frame count differs ({len(frames_a)} vs {len(frames_b)})"
    for idx, (fa, fb) in enumerate(zip(frames_a, frames_b, strict=True), start=1):
        if fa.size != fb.size:
            return f"frame {idx} resolution differs ({fa.size} vs {fb.size})"
        dist = hamming_distance(dhash64(fa), dhash64(fb))
        ssim = frame_ssim(fa, fb)
        if ssim < min_ssim and dist > max_hamming:
            return f"frame {idx} disagrees (SSIM={ssim:.3f} < {min_ssim:.2f}, dHash distance={dist} > {max_hamming})"
        if ssim < min_ssim - 0.15:
            return f"frame {idx} SSIM too low ({ssim:.3f} < {min_ssim:.2f})"
    return None


def _mp4_top_boxes(data: bytes) -> list[tuple[str, int]]:
    boxes: list[tuple[str, int]] = []
    pos = 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        if size < 8 or pos + size > len(data):
            break
        boxes.append((kind.decode("ascii", errors="replace"), size))
        pos += size
    return boxes


def _compare_mp4_fallback(first: bytes, second: bytes) -> str | None:
    boxes_a = _mp4_top_boxes(first)
    boxes_b = _mp4_top_boxes(second)
    if not any(kind == "ftyp" for kind, _ in boxes_a) or not any(kind == "ftyp" for kind, _ in boxes_b):
        return "invalid MP4 container (missing ftyp box)"
    if hashlib.sha256(first).digest() != hashlib.sha256(second).digest():
        ratio = abs(len(first) - len(second)) / max(len(first), len(second), 1)
        if ratio > 0.35:
            return f"video payloads diverge substantially ({len(first)} vs {len(second)} bytes)"
        return "video digest mismatch (ffmpeg unavailable for perceptual comparison)"
    return None


def compare_videos(
    first: bytes,
    second: bytes,
    *,
    min_ssim: float = DEFAULT_MIN_SSIM,
    max_hamming: int = DEFAULT_MAX_HAMMING,
) -> str | None:
    """Return None when two MP4 videos agree, else a human-readable rejection reason."""
    if not first or not second:
        return "empty video output"
    if first == second:
        return None
    if shutil.which("ffmpeg"):
        frames_a = extract_video_frames(first)
        frames_b = extract_video_frames(second)
        return compare_frame_sequences(frames_a, frames_b, min_ssim=min_ssim, max_hamming=max_hamming)
    return _compare_mp4_fallback(first, second)


def compare_stored_videos(
    storage,
    original_key: str,
    check_key: str,
    *,
    min_ssim: float = DEFAULT_MIN_SSIM,
    max_hamming: int = DEFAULT_MAX_HAMMING,
) -> str | None:
    """``Workload.compare`` for an encoded MP4 video."""
    diff = compare_videos(
        storage.read(original_key, MAX_VIDEO_BYTES),
        storage.read(check_key, MAX_VIDEO_BYTES),
        min_ssim=min_ssim,
        max_hamming=max_hamming,
    )
    return f"{original_key.rsplit('/', 1)[-1]}: {diff}" if diff else None
