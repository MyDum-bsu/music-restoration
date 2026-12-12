"""Measure spectral shape, the short-time envelope and sample slopes after delivery.

This independent reader has no role in candidate selection. Run after
research.v4_album_benchmark with the same manifest and baseline WAVs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import signal

from research.bench_declipping import _digest, reconstruction_metrics
from research.v4_album_benchmark import DOCS, ROOT, _albums
from rnext.album.pcm import decode

ARMS = ("input", "baseline", "aspade", "SS_PEW", "delivery")
METRICS = ("spectral_convergence_pct", "envelope_p95_db", "first_difference_error_pct")


def _relative_error(x, y):
    return 100 * np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-12)


def _spectrum(x, n):
    return np.abs(signal.stft(x, window="hann", nperseg=n, noverlap=3*n//4,
                              boundary=None, padded=False)[2])


def _rms(x, length):
    frames = np.lib.stride_tricks.sliding_window_view(x, length)[::length//2]
    return np.sqrt(np.einsum("ij,ij->i", frames, frames) / length)


def compare(reference, estimate, rate):
    """Apply just one waveform gain before measuring the three errors. No time shift."""
    if (reference.shape != estimate.shape or reference.ndim != 2 or reference.shape[1] != 1
            or len(reference) < max(8192, round(rate*.05)) or rate < 4000
            or not np.isfinite(reference).all() or not np.isfinite(estimate).all()):
        raise ValueError("expected aligned, finite mono waveforms")
    x = reference[:, 0].astype(np.float64)
    gain = reconstruction_metrics(reference, estimate)["gain_to_clean"]
    y = gain * estimate[:, 0].astype(np.float64)
    slopes = np.diff(x)
    if not np.any(slopes):
        raise ValueError("constant reference")
    spectral = np.mean([_relative_error(_spectrum(x, n), _spectrum(y, n))
                        for n in (512, 2048, 8192)])
    length = round(rate*.05)
    ref, out = _rms(x, length), _rms(y, length)
    active = ref >= ref.max() * .001
    error_db = 20 * np.log10(np.maximum(out[active], 1e-12) / ref[active])
    return dict(zip(METRICS, (float(spectral), float(np.percentile(abs(error_db), 95)),
                              float(_relative_error(slopes, np.diff(y)))), strict=True))


def _audio(path, digest, rate):
    if _digest(path) != digest:
        raise ValueError(f"waveform hash changed for {path.name}")
    x, sr = decode(path)
    if sr != rate:
        raise ValueError(f"sample rate mismatch for {path.name}")
    return x


def evaluate(before, albums, manifest, out):
    """Reopen actual files and reconcile the order and hashes with both runs."""
    groups = _albums(manifest)
    cases = json.loads((DOCS / "declipping-corpus.json").read_text())["cases"]
    inputs = {r["id"]: r for r in cases}
    old = json.loads((before / "results.json").read_text())
    if [r["id"] for r in old] != list(inputs):
        raise ValueError("unexpected baseline order")
    baseline = {r["id"]: r for r in old}
    with (albums / "v4-album-cases.csv").open(encoding="utf-8") as handle:
        observed = list(csv.DictReader(handle))
    if [r["recording"] for r in observed] != [c["id"] for group in groups.values() for c in group]:
        raise ValueError("unexpected album case order")
    delivered = {r["recording"]: r for r in observed}
    rows = []
    for level, group in groups.items():
        if level == "clean":
            continue
        release = albums / "releases" / level
        for case, flac in zip(group, sorted(release.glob("*.flac")), strict=True):
            key = case["id"]
            pin = inputs[key]
            prior = baseline[key]
            if prior["input"]["degraded"]["sha256"] != pin["degraded"]["sha256"]:
                raise ValueError("mismatched baseline source")
            clean, rate = decode(Path(case["clean"]["path"]))
            paths = {"input": (Path(case["degraded"]["path"]), pin["degraded"]["sha256"]),
                     "baseline": (before / (key + ".wav"), prior["output_sha256"]),
                     "delivery": (flac, delivered[key]["output_flac_sha256"])}
            for arm in ("aspade", "SS_PEW"):
                paths[arm] = (Path(case["references"][arm]["path"]), pin["references"][arm]["sha256"])
            for arm in ARMS:
                y = _audio(*paths[arm], rate)
                errors = compare(clean, y, rate)
                rows.append({"recording": key, "split": pin["split"], "arm": arm,
                             **{name: f"{value:.8f}" for name, value in errors.items()}})
    out.mkdir(parents=True, exist_ok=True)
    with (out / "v4-fidelity.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for split in ("all", "holdout"):
        for arm in ARMS:
            values = [[float(r[k]) for k in METRICS] for r in rows
                      if r["arm"] == arm and split in ("all", r["split"])]
            print(split, arm, len(values), dict(zip(METRICS, np.median(values, axis=0).tolist())))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/declipping/benchmark-manifest.json")
    for flag in ("before", "albums", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
