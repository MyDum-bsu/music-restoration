"""Reconcile paired benchmark runs, verify controls and execute the multi-master Arena.

Usage: python -m research.v4_benchmark --before RUN1 --after RUN2 --out REPORT
Only the small CSV and summary are intended for publication.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from research.bench_declipping import _digest, _read, reconstruction_metrics

REPO = Path(__file__).resolve().parents[1]
ARMS = ("baseline", "v4", "aspade", "SS_PEW")


def summary(rows):
    """Calculate medians over cases, and separately over paired differences."""
    scores = np.array([[r[k] for k in ARMS] for r in rows])
    return {"n": len(rows), "median_delta_sdr_db": dict(zip(ARMS, np.median(scores, axis=0))),
            "mean_delta_sdr_db": dict(zip(ARMS, scores.mean(axis=0))),
            "minimum_delta_sdr_db": dict(zip(ARMS, scores.min(axis=0))),
            "paired": {
                key: {"wins": int((scores[:, 1] > scores[:, k]).sum()),
                      "median_v4_minus_reference_db": float(np.median(scores[:, 1] - scores[:, k]))}
                for k, key in enumerate(ARMS) if key != "v4"}}


def compare(before: Path, after: Path, out: Path):
    """Use actual rendered WAVs. Never accept a missing, failed or mislabeled case."""
    results = [json.loads((p / "results.json").read_text()) for p in (before, after)]
    catalog = json.loads((REPO / "docs/validation/declipping-corpus.json").read_text())
    holdout = {r["recording"] for r in csv.DictReader(
        (REPO / "docs/validation/clipping-holdout.csv").read_text().splitlines())}
    if len(catalog["cases"]) != 40 or len(holdout) != 7:
        raise ValueError("unexpected validation protocol")
    out.mkdir(parents=True, exist_ok=True)
    rows, groups = [], defaultdict(list)
    releases = {}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for expected, old, new in zip(catalog["cases"], *results, strict=True):
            case = new["input"]
            name = expected["id"]
            if (old["id"] != name or new["id"] != name or old["input"] != case
                    or case["split"] != expected["split"]):
                raise ValueError(f"mismatched case {name}")
            for key in ("clean", "degraded"):
                if case[key]["sha256"] != expected[key]["sha256"]:
                    raise ValueError(f"mismatched {key} {name}")
            clean, sr, _ = _read(case["clean"])
            x, _, _ = _read(case["degraded"])
            source = reconstruction_metrics(clean, x)["scale_aligned_sdr_db"]
            row = {"recording": name, "split": case["split"], "v4_status": new["status"],
                   "input_sdr_db": source, "v4_output_sha256": new["output_sha256"]}
            paths = {"orig": Path(case["degraded"]["path"]), "clean": Path(case["clean"]["path"])}
            for label, run, result in zip(ARMS[:2], (before, after), (old, new)):
                path = run / (name + ".wav")
                if _digest(path) != result["output_sha256"]:
                    raise ValueError(f"wrong rendered file {name}")
                rate, audio = wavfile.read(path)
                y = audio.reshape(-1, 1) if audio.ndim == 1 else audio
                if rate != sr or y.shape != x.shape or not np.isfinite(y).all():
                    raise ValueError(f"unusable PCM {name}")
                paths[label] = path
                if source is None:
                    if not np.array_equal(x, y) or result["status"] != "kept_original":
                        raise ValueError(f"clean control processed {name}")
                else:
                    row[label] = reconstruction_metrics(clean, y)["scale_aligned_sdr_db"] - source
                    if abs(row[label] - result["delta_sdr_db"]) > 1e-7:
                        raise ValueError(f"score mismatch {name}")
            rows.append(row)
            if source is None:
                groups["clean"].append(row)
                continue
            for label in ARMS[2:]:
                spec = case["references"][label]
                if spec["sha256"] != expected["references"][label]["sha256"]:
                    raise ValueError(f"wrong reference {name} {label}")
                ref, rate, _ = _read(spec)
                if rate != sr or ref.shape != x.shape:
                    raise ValueError(f"unaligned reference {name} {label}")
                row[label] = reconstruction_metrics(clean, ref)["scale_aligned_sdr_db"] - source
                paths[label] = Path(spec["path"])
            recording, level = name.rsplit("_sdr", 1)
            groups["damaged"].append(row)
            groups[level].append(row)
            if recording in holdout and level == "15":
                groups["original_seven"].append(row)
            release = f"SQAM_{level}"
            releases.setdefault(level, {"release": release, "orig": f"{release}/orig",
                "masters": {k: f"{release}/{k}" for k in ("clean", *ARMS[2:])},
                "candidates": {k: f"{release}/{k}" for k in ARMS[:2]}})
            for label, path in paths.items():
                dest = root / release / label / f"{len(groups[level]):02d}-{recording}.wav"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
        if (len(groups["clean"]), len(groups["damaged"]), len(groups["original_seven"])) != (10, 30, 7):
            raise ValueError("incomplete comparison")
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"releases": list(releases.values())}))
        subprocess.run([sys.executable, str(REPO / "scripts/eval_vs_masters.py"),
                        "--manifest", str(manifest), "--out-dir", str(out / "arena"),
                        "--report", str(out / "arena/REPORT.md")], check=True)
    arena = json.loads((out / "arena/summary.json").read_text())["releases"]
    if len(arena) != 3 or any(r["tracks"] != 10 for r in arena):
        raise ValueError("arena lost tracks")
    doc = {"metric": "scalar-aligned waveform SDR gain, dB, no time shift",
           "clean_controls_identical": len(groups.pop("clean")),
           "implementation_sha256": json.loads((after / "protocol.json").read_text())["implementation_sha256"],
           "sets": {name: summary(values) for name, values in groups.items()},
           "arena_mean_absolute_gaps_to_clean": {
               arm: {metric: float(np.mean([r["pairwise_distance_matrix"][arm]["clean"][metric]
                                            for r in arena]))
                     for metric in ("dr14", "crest_db", "true_peak_db", "lufs", "band_rms_db")}
               for arm in ("orig", *ARMS)}}
    with (out / "v4-cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, [*rows[0], *ARMS], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "v4-summary.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("before", "after", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
