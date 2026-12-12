"""Offline production-path verification on public recordings through tagged FLAC.

Run with python -m research.v4_album_benchmark --out <fresh-directory>.
No reference is exposed to the processor. Results are scored only after delivery.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np

from research.bench_declipping import _digest, _read, reconstruction_metrics
from rnext.album.pipeline import Request, process
from rnext.album.quality import decode
from rnext.album.store import State, inventory
from rnext.dsp.mastering import DEFAULT_ITERATIONS, EXTENDED_ITERATIONS

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/validation"


def _ffmpeg_peak(path):
    """Cross-check the album meter against FFmpeg's independent EBU R128 filter."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-xerror", "-v", "error", "-i", str(path), "-map", "0:a:0",
         "-af", "ebur128=peak=true:metadata=1,ametadata=print:key=lavfi.r128.true_peak:file=-",
         "-f", "null", "-"], capture_output=True, text=True, timeout=120, check=True)
    values = [float(line.split("=", 1)[1]) for line in proc.stdout.splitlines()
              if line.startswith("lavfi.r128.true_peak=")]
    if not values or not all(math.isfinite(peak) and peak >= 0 for peak in values) or max(values) == 0:
        raise ValueError(f"missing or invalid FFmpeg meter reading for {path.name}")
    # Each linear-amplitude reading has three decimals. Even its upper
    # quantization bound must fit beneath the ceiling.
    if 20*math.log10(max(values)+.0005) > -1:
        raise ValueError(f"FFmpeg true peak exceeds ceiling for {path.name}")
    return 20*math.log10(max(values))


def _albums(manifest):
    expected = json.loads((DOCS / "declipping-corpus.json").read_text())["cases"]
    cases = json.loads(manifest.read_text())["cases"]
    groups = {label: [] for label in ("clean", "07", "15", "20")}
    for case, pin in zip(cases, expected, strict=True):
        if case["id"] != pin["id"] or case["split"] != pin["split"]:
            raise ValueError("unexpected benchmark order")
        for key in ("degraded", "clean"):
            if case[key]["sha256"] != pin[key]["sha256"] or _digest(Path(case[key]["path"])) != pin[key]["sha256"]:
                raise ValueError(f"incorrect {key} hash for {pin['id']}")
        level = "clean" if pin["split"] == "clean_control" else pin["id"].rsplit("_sdr", 1)[1]
        groups[level].append(case)
    if any(len(group) != 10 for group in groups.values()):
        raise ValueError("expected four ten-track albums")
    return groups


def _run(state, out, label, cases, extended_declip):
    src, dest = out / "inputs" / label, out / "releases" / label
    src.mkdir(parents=True, exist_ok=True)
    for i, case in enumerate(cases, 1):
        dst = src / f"{i:03d}.wav"
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            shutil.copyfile(case["degraded"]["path"], tmp)
            tmp.replace(dst)
        if _digest(dst) != case["degraded"]["sha256"]:
            raise ValueError("fixture changed")
    request = Request(f"SQAM - {label}", str(dest), sources=(str(src),), offline=True,
                      drive=False, usd_micro=0, extended_declip=extended_declip)
    result = process(state, request, progress=lambda stage, job: print(label, stage, flush=True))
    if any(result["spend_or_reserved_micro"].values()):
        raise ValueError("unexpected external cost")
    report = json.loads((dest / "report.json").read_text())
    checks = {line[66:]: line[:64] for line in (dest / "SHA256SUMS").read_text().splitlines()}
    files = inventory(dest)
    del files["SHA256SUMS"]
    if checks != files:
        raise ValueError("published checksums differ")
    if report["new_edge_clicks"] or report["max_tp_dbtp"] > -1 or len(report["boundaries"]) != 9:
        raise ValueError("album delivery failed")
    iterations = EXTENDED_ITERATIONS if extended_declip else DEFAULT_ITERATIONS
    if any(t["accepted"] and t["proposal"]["repair"]["iterations"] != iterations for t in report["tracks"]):
        raise ValueError("unexpected reconstruction schedule")
    return report, sorted(dest.glob("*.flac"))


def validate(manifest, out, extended_declip=False):
    """Run four isolated offline albums. Verify the files, channel count, alignment and decisions."""
    out = out.resolve()
    groups = _albums(manifest)
    proposals = {r["recording"]: r for r in csv.DictReader((DOCS / "v4-cases.csv").read_text().splitlines())}
    albums, rows, clean = {}, [], {}
    with State(out / "state") as state:
        for label, cases in groups.items():
            report, paths = _run(state, out, label, cases, extended_declip)
            albums[label] = {
                "accepted": sum(t["accepted"] for t in report["tracks"]),
                "bit_exact_pcm": sum(t["qc"]["bit_exact_pcm"] for t in report["tracks"]),
                "max_tp_dbtp": report["max_tp_dbtp"], "album_gain_db": report["album_gain_db"],
                "arc_drift_lu": report["arc_drift_lu"], "boundaries": len(report["boundaries"]),
                "new_edge_clicks": report["new_edge_clicks"],
                "max_derivative_error": max(t["derivative_error"] for t in report["boundaries"])}
            for case, path, track in zip(cases, paths, report["tracks"], strict=True):
                if track["source_sha256"] != case["degraded"]["sha256"]:
                    raise ValueError("unexpected track order")
                key = case["clean"]["sha256"]
                if key not in clean:
                    clean[key] = _read(case["clean"])[:2]
                ref, rate = clean[key]
                actual, sr = decode(path)
                if rate != sr or actual.shape != ref.shape:
                    raise ValueError("misaligned output")
                row = {"recording": case["id"], "split": case["split"], "accepted": track["accepted"],
                       "tp_dbtp": track["qc"]["tp_dbtp"], **track["qc"]["peak_meters"],
                       "ffmpeg_tp_dbtp": _ffmpeg_peak(path),
                       "pcm_identical": track["qc"]["bit_exact_pcm"],
                       "delta_sdr_db": None, "output_flac_sha256": _digest(path)}
                if label == "clean":
                    if track["accepted"] or not np.array_equal(actual, ref):
                        raise ValueError(f"modified control {case['id']}")
                else:
                    source = _read(case["degraded"])[0]
                    before = reconstruction_metrics(ref, source)["scale_aligned_sdr_db"]
                    if abs(before - float(proposals[case["id"]]["input_sdr_db"])) > 1e-7:
                        raise ValueError("mismatched benchmark")
                    after = reconstruction_metrics(ref, actual)["scale_aligned_sdr_db"]
                    row.update(delta_sdr_db=after - before)
                rows.append(row)
            albums[label]["ffmpeg_peak_dbtp"] = max(r["ffmpeg_tp_dbtp"] for r in rows[-len(cases):])
    holdout = {r["recording"] for r in csv.DictReader((DOCS / "clipping-holdout.csv").read_text().splitlines())}
    damaged = [r for r in rows if r["delta_sdr_db"] is not None]
    seven = [r for r in damaged if r["recording"].endswith("_sdr15") and r["recording"][:-6] in holdout]
    if len(damaged) != 30 or len(seven) != 7:
        raise ValueError("incomplete damaged or original holdout subset")
    summary = {"listening": "offline_mock", "albums": albums}
    for key, group in (("damaged", damaged), ("original_seven", seven),
                       ("all_holdout_levels", [r for r in damaged if r["split"] == "holdout"])):
        gains = [r["delta_sdr_db"] for r in group]
        summary[key] = {"n": len(gains), "median_delta_sdr_db": float(np.median(gains)),
                        "minimum_delta_sdr_db": min(gains), "mean_delta_sdr_db": float(np.mean(gains)),
                        "wins": {k: sum(r["delta_sdr_db"] > float(proposals[r["recording"]][k]) for r in group)
                                 for k in ("baseline", "aspade", "SS_PEW")}}
    with (out / "v4-album-cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "v4-albums.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    for group in (damaged, seven):
        gains = [r["delta_sdr_db"] for r in group]
        for key in ("baseline", "aspade", "SS_PEW"):
            benchmark = [float(proposals[r["recording"]][key]) for r in group]
            if min(gains) <= 0 or np.median(gains) < np.median(benchmark):
                raise ValueError(f"failed reconstruction gate against {key}, inspect v4-album-cases.csv")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/declipping/benchmark-manifest.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extended-declip", action="store_true")
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2))
