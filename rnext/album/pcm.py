"""Native mono/stereo decoding for the common lossless formats."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import wave

from mutagen import MutagenError
from mutagen.flac import FLAC
import numpy as np

from rnext import features


def _unpack(raw, channels, width, frames):
    if not frames or len(raw) != frames * channels * width:
        raise ValueError("inconsistent PCM frame count")
    if width == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        pcm *= 1 / 32768
    else:
        # Sign-extend little-endian 24-bit words in bounded batches.
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        pcm = np.empty(len(packed), dtype=np.float32)
        for i in range(0, len(packed), 524288):
            block = packed[i:i+524288]
            words = np.zeros((len(block), 4), dtype=np.uint8)
            words[:, 1:] = block
            pcm[i:i+len(block)] = words.view("<i4").ravel()
        pcm *= 1 / 2147483648
    return pcm.reshape(-1, channels)


def _flac(path, binary):
    try:
        info = FLAC(path).info
    except MutagenError as exc:
        raise ValueError("invalid FLAC metadata") from exc
    if info.bits_per_sample not in (16, 24) or not info.total_samples:
        return None
    if info.channels not in (1, 2):
        raise ValueError("unsupported channel count")
    # The CLI checks frame CRCs. Check the decoded STREAMINFO MD5 as well,
    # since the exit code alone need not distinguish a missing integrity tag.
    result = subprocess.run([binary, "--silent", "--decode", "--stdout", "--force-raw-format",
                             "--endian=little", "--sign=signed", str(path.absolute())],
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=1800)
    if result.returncode:
        raise ValueError(f"FLAC decoding failed for {path.name}")
    raw = result.stdout
    if info.md5_signature and info.md5_signature != int(hashlib.md5(raw, usedforsecurity=False).hexdigest(), 16):
        raise ValueError(f"FLAC PCM checksum mismatch for {path.name}")
    return _unpack(raw, info.channels, info.bits_per_sample//8, info.total_samples), info.sample_rate


def _wave(path):
    try:
        with wave.open(str(path), "rb") as stream:
            width, channels = stream.getsampwidth(), stream.getnchannels()
            if width in (2, 3) and channels in (1, 2):
                frames = stream.getnframes()
                raw = stream.readframes(frames)
                return _unpack(raw, channels, width, frames), stream.getframerate()
    except (wave.Error, EOFError):
        # Includes unsupported headers such as IEEE float and RF64.
        return None


def decode(path):
    """Verify the frame count, preserve native channels and reject nonfinite streams."""
    path = Path(path)
    native = None
    if path.suffix.lower() == ".wav":
        native = _wave(path)
    elif path.suffix.lower() == ".flac" and (binary := shutil.which("flac")):
        native = _flac(path, binary)
    x, sr = native or features.decode_f32(str(path), strict=True, channels=None)
    if (x.ndim != 2 or x.shape[1] not in (1, 2) or not x.size
            or not np.isfinite(x).all() or sr < 4000):
        raise ValueError(f"invalid native PCM for {path.name}")
    return x, sr
