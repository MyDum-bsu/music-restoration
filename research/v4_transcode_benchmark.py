"""Test the edition screen on pinned recordings, real MP3 transcodes and native-rate controls.

Only temporary files contain audio. The cutoff-only column records the decision
before the interpolation-image check. Neither check proves the codec of an unknown file.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy import signal
from scipy.io import wavfile

from research.bench_declipping import _digest
from research.corpus_synth import _clean_music_signal
from research.v4_album_benchmark import ROOT, _albums
from rnext.album.pcm import decode
from rnext.album.sources import _resampling_image, cutoff_evidence

BITRATES = (128, 192, 320)
FIELDS = ("recording", "split", "original_hz", "bitrate_kbps", "rate", "cutoff_only", "margin_1khz", "suspect",
          "edge_hz", "drop_db", "reason", "prior_rate_hz", "coherent_width_hz", "file_sha256")


def _material(sr, seconds):
    rng = np.random.default_rng(44817+sr)
    n = sr*seconds
    t = np.arange(n)/sr
    for freq in (5000, 9000, 15000):
        soft = _clean_music_signal(45461+freq, sr, seconds, quiet_tail=True, percussive=False)[:, :1]
        filt = signal.butter(8, freq, fs=sr, output="sos")
        for label, x in (("soft", soft), ("filtered-noise", rng.normal(scale=.05, size=(n, 1)))):
            yield f"{label}-{freq}", signal.sosfilt(filt, x, axis=0)*.7
    notes = sum(np.sin(2*np.pi*f*t)*np.exp(-2.5*(t % .75)) for f in
                (331.4, 551.5, 665.2, 999.9, 1333., 4203.8, 4900))
    yield "partials", .075*notes[:, None]
    yield "faint-partials", .003*notes[:, None]
    yield "single-transient", rng.normal(size=(n, 1))*.1*np.exp(-120*abs(t-2.))[:, None]
    yield "periodic", np.tile(rng.normal(size=(sr//10, 1)), (seconds*10, 1))*.12


def _controls(sr):
    rng = np.random.default_rng(921)
    t = np.arange(sr*3)/sr
    white = rng.standard_normal((len(t), 2))*.05
    yield "white", white
    yield "quiet", white*1e-4
    yield "sparse", np.tile(np.sin(np.pi*1266*t)[:, None], (1, 2))*.55
    yield "mixed", _clean_music_signal(4415, sr, 3., percussive=True)
    yield "faint", _clean_music_signal(55371, sr, 3., percussive=False)
    for name, freq, order in (("dark", 9000, 6), ("vintage", 12000, 10), ("bright", 17500, 5),
                              ("hf-rolloff", 18000, 12), ("narrow", 4000, 4)):
        yield name, signal.sosfilt(signal.butter(order, freq, fs=sr, output="sos"), white, axis=0)
    yield from _material(sr, 3)


def _bass_controls(sr):
    """Native high-rate FM notes with noise floors spanning 105 dB."""
    t = np.arange(3*sr)/sr
    for i in range(8):
        rng = np.random.default_rng(sr+i)
        mod = .7*np.cos(2*np.pi*(2+i/10)*t)
        bass = sum(np.sin(2*np.pi*f*t + mod + rng.uniform(0., 2*np.pi))
                   for f in rng.uniform(55., 800., size=8))
        x = .069*bass*np.exp(-2*(t % .81)) + rng.normal(size=len(t))*10**(-2-i*.75)
        yield f"fm-{i}", x[:, None]


def _transcode(source, temp, bitrate):
    mp3, flac = temp / "copy.mp3", temp / "copy.flac"
    base = ["ffmpeg", "-xerror", "-nostdin", "-v", "error", "-y", "-i"]
    subprocess.run([*base, str(source), "-map_metadata", "-1", "-c:a", "libmp3lame",
                    "-b:a", f"{bitrate}k", str(mp3)], check=True, timeout=60)
    subprocess.run([*base, str(mp3), "-ar", "96000", "-sample_fmt", "s32", "-map_metadata", "-1",
                    "-c:a", "flac", str(flac)], check=True, timeout=60)
    return flac


def _row(name, split, original, bitrate, samples, rate, path=None):
    if bitrate and rate != 96000:
        raise ValueError("incorrect transcode sample rate")
    facts = cutoff_evidence(samples, rate)
    before = facts["suspect"] and facts.get("reason") != "resampling_image"
    # The wider 1 kHz exclusion used a strict subset of the current bins.
    narrow = before or (facts["suspect"] and _resampling_image(samples, rate, edge_bins=80) is not None)
    return dict(recording=name, split=split, original_hz=original, bitrate_kbps=bitrate,
                rate=rate, cutoff_only=before, margin_1khz=narrow, **facts,
                file_sha256=_digest(path) if path else None)


def cases(manifest, temp):
    groups = _albums(manifest)
    splits = {r["id"].removesuffix("_sdr07"): r["split"] for r in groups["07"]}
    for source in groups["clean"]:
        path = Path(source["clean"]["path"])
        name = source["id"].removesuffix("_clean")
        x, sr = decode(path)
        yield _row(name, splits[name], sr, 0, x, sr, path)
        for bitrate in BITRATES:
            dest = _transcode(path, temp, bitrate)
            yield _row(name, splits[name], sr, bitrate, *decode(dest), dest)
    for sr in (44100, 48000):
        for i, (name, x) in enumerate(_material(sr, 4)):
            path = temp / "raw.wav"
            wavfile.write(path, sr, np.rint(x*32768).clip(-32768, 32767).astype("<i2"))
            bitrate = BITRATES[i % len(BITRATES)]
            dest = _transcode(path, temp, bitrate)
            yield _row(name, "synthetic", sr, bitrate, *decode(dest), dest)
    for sr in (88200, 96000, 176400, 192000):
        for name, x in _controls(sr):
            pcm = (np.rint(x*8388608)/8388608).astype("f")
            yield _row(name, "synthetic", sr, 0, pcm, sr)
        for name, x in _bass_controls(sr):
            pcm = (np.rint(x*8388608)/8388608).astype("f")
            yield _row(name, "low_band", sr, 0, pcm, sr)
    # Separate challenge for marginal 48 kHz sources. Alternate mono and stereo.
    sr = 48000
    for i in range(24):
        freq = (4000, 8000, 13000, 16000)[i % 4]
        bitrate = BITRATES[i % 3]
        x = _clean_music_signal(758421+i, sr, 4., quiet_tail=(i//3) % 2 == 0)[:, :1+i % 2]
        x = signal.sosfilt(signal.butter(8, freq, fs=sr, output="sos"), x, axis=0)*.61
        path = temp / "source.wav"
        wavfile.write(path, sr, np.rint(x*32768).astype("<i2"))
        dest = _transcode(path, temp, bitrate)
        yield _row(f"soft-{i:02d}", "low_band", sr, bitrate, *decode(dest), dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/declipping/benchmark-manifest.json")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        rows = list(cases(args.manifest, Path(tmp)))
    with (args.out / "v4-transcodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for split in ("public", "synthetic", "low_band"):
        for bitrate in (0, *BITRATES):
            labels = ("calibration", "holdout") if split == "public" else (split,)
            cases_for_rate = [r for r in rows if r["split"] in labels and r["bitrate_kbps"] == bitrate]
            print(split, bitrate, "kbps",
                  "cutoff", sum(r["cutoff_only"] for r in cases_for_rate),
                  "1 kHz margin", sum(r["margin_1khz"] for r in cases_for_rate),
                  "combined", sum(r["suspect"] for r in cases_for_rate), "of", len(cases_for_rate))
    if len(rows) != 196 or any(r["suspect"] and not r["bitrate_kbps"] for r in rows):
        raise ValueError("unexpected counts or a false positive on a native-rate control")


if __name__ == "__main__":
    main()
