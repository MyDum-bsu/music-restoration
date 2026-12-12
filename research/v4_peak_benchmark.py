"""Offline peak stress sweep. Each 0.5 s input is an independent trim-authorized case."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import firwin, resample_poly

from rnext.album import peaks
from rnext.album.quality import album_attenuation
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.mastering import CEILING

KERNEL = firwin(16*128+1, 1/16, window=("kaiser", 10))


def _check(x):
    """Longer independent 16x interpolation. This result is never used for planning."""
    peak = np.abs(resample_poly(x, 16, 1, window=KERNEL)).max()
    return float(20*np.log10(peak))


def _pcm24(x):
    return (np.rint(x*8388608)/8388608).astype("f")


def cases():
    for sr in (44100, 48000, 96000, 22050):
        t = np.arange(sr//2)
        signals = {"white": np.random.default_rng(901).normal(size=len(t)),
                   "sinc": np.sinc((t-len(t)/2-.5)*.92)}
        for freq in (.2, .25, .33, .36, .38, .4, .42, .44, .45, .46, .47, .48, .49, .499):
            signals[str(freq)] = np.sin(2*math.pi*freq*(t+.37)) * np.hanning(len(t))
        for label, x in signals.items():
            # Set all 64 controls to the previous nominal 4x target.
            x = _pcm24(x * 10**((-1.06-true_peak_dbfs(x, sr))/20))
            before = peaks.measure(x[:, None], sr, true_peak_dbfs(x, sr))
            gain = album_attenuation(max(before.values()))
            y = _pcm24(x.astype(float)*10**(gain/20))
            after = peaks.measure(y[:, None], sr, true_peak_dbfs(y, sr)) if gain else before
            yield {"rate": sr, "signal": label, "before": before, "after": after,
                   "pre16": _check(x), "post16": _check(y), "gain": gain}


def summarize(rows):
    result = {"policy": peaks.POLICY, "n": len(rows), "attenuated": sum(r["gain"] < 0 for r in rows)}
    for stage, meter in (("before", "pre16"), ("after", "post16")):
        result[stage] = {
            "over_ceiling": sum(max(r[stage].values()) > CEILING for r in rows),
            "over_ceiling_16x": sum(r[meter] > CEILING for r in rows),
            "max_16x_dbtp": max(r[meter] for r in rows),
            "max_dbtp": {key: max(r[stage][key] for r in rows) for key in rows[0][stage]},
        }
    result["worst_before"] = max(rows, key=lambda r: max(r["before"].values()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out / "peaks.jsonl").open("w") as stream:
        for row in cases():
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            rows.append(row)
    result = summarize(rows)
    (out / "v4-peaks.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if len(rows) != 64 or result["after"]["over_ceiling"] or result["after"]["over_ceiling_16x"]:
        raise ValueError("delivery peak regression, inspect peaks.jsonl")
    print(json.dumps(result, indent=2))
