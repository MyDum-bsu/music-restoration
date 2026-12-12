"""Read-only comparisons with independently supplied, numbered masters after QA."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

import numpy as np
from scipy import signal

from rnext.album import quality, sources
from rnext.album.store import STAGES, fingerprint
from rnext.cloud.metrics import sha256_file


def _number(file):
    match = re.match(r"^\s*([0-9]{1,3})(?![0-9])", file.stem)
    return int(match[1]) if match else None


def _agreement(x, y):
    """Use one alignment for both stereo channels. Retain absolute polarity."""
    numerator = np.einsum("ij,ij->", x, y, dtype=np.float64)
    xx = np.einsum("ij,ij->", x, x, dtype=np.float64)
    yy = np.einsum("ij,ij->", y, y, dtype=np.float64)
    return float(np.clip(numerator / max(1e-20, np.sqrt(xx*yy)), -1., 1.))


def _lag(x, reference, sr):
    """Estimate a constant offset from a short central excerpt without remixing."""
    half = min(len(x) // 2, len(reference) // 2, sr * 6)
    if half < sr // 4:
        return None
    center = min(len(x), len(reference)) // 2
    sl = slice(center-half, center+half)
    peaks = sum(signal.correlate(reference[sl, c], x[sl, c], method="fft")
                for c in range(x.shape[1]))
    margin = min(2*sr, half//2)
    mid = len(peaks)//2
    return int(np.argmax(peaks[mid-margin:mid+margin+1])) - margin


def compare(source: Path, output: Path, reference: Path):
    """Score the same overlap on both sides. A reference need not be clean or preferable."""
    try:
        x, rate = quality.decode(source)
        ref, sr = quality.decode(reference)
        if sr != rate or ref.shape[1] != x.shape[1]:
            return {"status": "format_mismatch"}
        if abs(len(ref)-len(x)) > sr*2:
            return {"status": "duration_mismatch"}
        lag = _lag(x, ref, rate)
        if lag is None:
            return {"status": "too_short"}
        a, b = max(-lag, 0), max(lag, 0)
        n = min(len(x)-a, len(ref)-b)
        x, ref = x[a:a+n], ref[b:b+n]
        before = _agreement(x, ref)
        if before < .70:
            return {"status": "alignment_uncertain", "correlation": before}
        y, output_rate = quality.decode(output)
        if output_rate != sr or y[a:a+n].shape != x.shape:
            raise ValueError("incompatible output")
        y = y[a:a+n]
        original = quality.integrated_lufs(x, sr)
        delivered = quality.integrated_lufs(y, sr)
        master = quality.integrated_lufs(ref, sr)
        return {"status": "matched", "lag_frames": lag, "frames": n,
                "correlation_source": before, "correlation_delivery": _agreement(y, ref),
                "lufs": {"source": original, "reference": master, "delivery": delivered},
                "tp_dbtp": {"source": quality.true_peak_dbfs(x, sr),
                            "reference": quality.true_peak_dbfs(ref, sr),
                            "delivery": quality.true_peak_dbfs(y, sr)}}
    except (subprocess.SubprocessError, OSError, ValueError, IndexError, KeyError):
        return {"status": "unreadable"}


def evaluate(state, job, root, tracks):
    """Compare orig/ against sibling masters/<alias>/. Nothing here changes a candidate."""
    if root.name != "orig":
        return []
    folder = root.parent / "masters"
    if not folder.is_dir() or folder.is_symlink():
        return []
    result = []
    for side in sorted(folder.iterdir(), key=sources.natural):
        if side.is_symlink() or not side.is_dir() or side.name.startswith("."):
            continue
        index = {}
        for path in side.iterdir():
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in sources.AUDIO:
                index.setdefault(_number(path), []).append(path)
        rows = []
        for track in tracks:
            number = _number(track["source"])
            matches = index.get(number, []) if number else []
            if len(matches) != 1:
                rows.append({"track": track["id"], "status": "duplicate" if matches else "unmatched"})
                continue
            reference = matches[0]
            digest = sha256_file(reference)
            unit = "master-" + fingerprint(side.name)[:16] + "-" + track["id"]
            deps = [track["sha256"], track["tagged"].digest, digest]
            item = state.step(job, STAGES[4], unit, deps, lambda _: compare(
                track["source"], track["master"], reference))
            if sha256_file(reference) != digest:
                raise ValueError("reference changed during comparison")
            rows.append({"track": track["id"], "sha256": digest, **item.data})
        result.append({"name": side.name, "matched": sum(r["status"] == "matched" for r in rows),
                       "tracks": rows})
    return result
