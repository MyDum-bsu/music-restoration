"""Independent peak checks on native PCM, including the end of short tracks."""
from __future__ import annotations

import math
import subprocess

import numpy as np
from scipy import signal

POLICY = "polyphase4-r128-kaiser8-v1"


def _maximum(raw, key, *, silence=False):
    readings = []
    for line in raw.splitlines():
        if line.startswith(key):
            value = float(line[len(key):])
            if silence and value == -math.inf:
                value = -240.
            if not math.isfinite(value) or (not silence and value < 0):
                raise ValueError("nonfinite or invalid peak meter reading")
            readings.append(value)
    if not readings:
        raise ValueError("missing peak meter reading")
    return max(readings)


def measure(x, sr, four_x_db, *, timeout=1800):
    """Keep the largest of three estimates. Input can exceed unity before trim.

    FFmpeg's R128 meter and the native 4x grid can both miss a maximum
    between their respective sampling instants. Measure a longer 8x sinc
    interpolator too. Only scalar readings cross the output pipes. Padding
    flushes the trailing partial 100 ms block and never reaches the master.
    """
    chain = (
        f"apad=pad_len={sr // 5},ebur128=peak=true:metadata=1,"
        r"ametadata=print:key=lavfi.r128.true_peak:file=pipe\\:2,"
        f"aresample={8*sr}:filter_size=96:kaiser_beta=10:cutoff=1.0:osf=flt,"
        "astats=metadata=1:measure_perchannel=none:measure_overall=Peak_level,"
        "ametadata=print:key=lavfi.astats.Overall.Peak_level:file=-"
    )
    audio = np.ascontiguousarray(x, dtype="<f4")
    proc = subprocess.run(
        ["ffmpeg", "-xerror", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(sr),
         "-ac", str(x.shape[1]), "-i", "-", "-af", chain, "-f", "null", "-"],
        input=memoryview(audio).cast("B"), capture_output=True, check=True, timeout=timeout)
    r128 = _maximum(proc.stderr, b"lavfi.r128.true_peak=")
    high = _maximum(proc.stdout, b"lavfi.astats.Overall.Peak_level=", silence=True)
    # R128 metadata has only three decimal places in linear amplitude.
    upper = 20 * math.log10(r128 + .0005) if r128 else -240.
    if not math.isfinite(four_x_db):
        raise ValueError("invalid polyphase peak")
    return {"polyphase4_dbtp": four_x_db, "r128_upper_dbtp": upper, "kaiser8_dbtp": high}


_SEAM_FILTER = signal.firwin(2*48*16+1, 1/16, window=("kaiser", 10))


def edge_peak(left, right):
    """Check the continuous seam with real neighbours, excluding artificial outer ends."""
    joint = np.concatenate([left, right])
    peak = 0.
    for factor, window, radius in ((4, ("kaiser", 5.), 16), (16, _SEAM_FILTER, 64)):
        values = signal.resample_poly(joint, factor, 1, axis=0, window=window)
        region = slice(max(0, len(left) - radius) * factor, (len(left) + radius) * factor)
        peak = max(peak, float(np.max(abs(values[region]), initial=0)))
    return 20*math.log10(max(peak, 1e-12))
