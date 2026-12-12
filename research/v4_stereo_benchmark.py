"""Offline stereo stress album, separate from the public mono reconstruction corpus.

Run with python -m research.v4_stereo_benchmark --out <workdir>.
The E4 stereo rubric is applied to decoded delivery. Pre-gain solver invariants
are tested separately. No sealed tracks, audio services or GPU are accessed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from research.bench_declipping import reconstruction_metrics
from research.corpus_synth import _clean_music_signal, apply_operator, write_wav
from research.e4_stereo_freeze import _synth_ild_itd_stereo, _synth_pre_echo_stress
from research.v4_album_benchmark import _ffmpeg_peak
from rnext.album.pcm import decode
from rnext.album.pipeline import Request, process
from rnext.album.store import State
from rnext.dsp.stereo_safety import check_stereo_safety_gates, evaluate_stereo_safety

RATE, DURATION = 48000, 4


def cases():
    """Use independent seeds with the existing stereo generators and one common rate."""
    for i, (label, op) in enumerate((
        ("correlated", {"threshold_dbfs": -6}),
        ("3.5 dB pan and 16 frame offset", {"threshold_dbfs": -7}),
        ("left only", {"threshold_dbfs": -6, "channel_mode": "left_only"}),
        ("asymmetric right with dither", {"threshold_dbfs": -6, "channel_mode": "right_only",
                                           "pos_scale": .72, "bits": 16, "dither": True}),
        ("sharp attacks", {"threshold_dbfs": -6}),
        ("quiet tail", {"threshold_dbfs": -7}),
        ("late damage", {"operator": "late_clip", "defect_start_s": 1.2, "threshold_dbfs": -8}),
        ("negative polarity", {"threshold_dbfs": -6}),
        ("clean stereo", {"operator": "clean"}),
        ("percussion", {"operator": "clean", "bits": 16}),
        ("intentional saturation", {"operator": "intentional_saturation", "drive": 5., "bits": 16}),
        ("soft limiter", {"operator": "soft_limiter", "knee": .55}),
    )):
        spec = {"operator": "hard_clip", "bits": 24, **op}
        args = (25340+i, RATE, DURATION)
        if i == 1:
            clean = _synth_ild_itd_stereo(*args)
        elif i == 4:
            clean = _synth_pre_echo_stress(*args)
        else:
            clean = _clean_music_signal(*args, quiet_tail=i == 5, percussive=i == 9)
        if i == 7:
            clean[:, 1] = -clean[:, 0]
        degraded, mask, _ = apply_operator(clean, RATE, spec, seed=32512+i)
        if bool(mask.any()) != (i < 8):
            raise ValueError(f"unexpected synthesized mask for {label}")
        # A fixed pad keeps both clean and intentionally saturated originals
        # under the ceiling while retaining each synthesized defect.
        yield label, spec["bits"], clean*.72, degraded*.72, mask


def validate(out, extended_declip=False):
    out = out.resolve()
    inputs, release = out / "sources", out / "release"
    inputs.mkdir(parents=True, exist_ok=True)
    for i, (_, bits, _, signal, _) in enumerate(cases(), 1):
        temp = inputs / "tmp.wav.part"
        write_wav(temp, RATE, signal, bits=bits, seed=6149+i)
        temp.replace(inputs / f"{i:03d}.wav")
    with State(out / "state") as state:
        request = Request("Stereo - Safety", str(release), sources=(str(inputs),), offline=True,
                          drive=False, usd_micro=0, extended_declip=extended_declip)
        result = process(state, request, progress=lambda stage, job: print(stage, flush=True))
    report = json.loads((release / "report.json").read_text())
    summary = {"listening": "offline_mock", "sample_rate": RATE, "seconds_per_track": DURATION,
               "album_gain_db": report["album_gain_db"], "max_tp_dbtp": result["max_tp_dbtp"],
               "arc_drift_lu": result["arc_drift_lu"], "boundaries": len(report["boundaries"]),
               "new_edge_clicks": report["new_edge_clicks"], "tracks": []}
    pairs = zip(cases(), sorted(inputs.glob("*.wav")), sorted(release.glob("*.flac")),
                report["tracks"], strict=True)
    for (name, bits, clean, _, mask), src, dst, decision in pairs:
        x, sr = decode(src)
        y, rate = decode(dst)
        if sr != RATE or sr != rate or x.shape != y.shape or y.shape != mask.shape:
            raise ValueError(f"unexpected delivered format for {name}")
        damaged = bool(mask.any())
        if not damaged and (decision["accepted"] or not np.array_equal(x, y)):
            raise ValueError(f"modified control {name}")
        reference = clean if damaged else x
        metrics = evaluate_stereo_safety(reference, x, y, sr, mask=mask, is_defect=damaged)["metrics"]
        gates = check_stereo_safety_gates(metrics, is_defect=damaged, require_pre_gain=False)
        diff = metrics["lr_corr_candidate"] - metrics["lr_corr_degraded"]
        if diff < -.02:
            raise ValueError(f"phase regression on {name}")
        delta = None
        if damaged:
            delta = (reconstruction_metrics(clean, y)["scale_aligned_sdr_db"]
                     - reconstruction_metrics(clean, x)["scale_aligned_sdr_db"])
        row = {"case": name, "bits": bits, "damaged_samples": int(mask.sum()),
               "repaired": decision["accepted"], "pcm_identical": bool(np.array_equal(x, y)),
               "peak_meters": decision["qc"]["peak_meters"],
               "delta_sdr_db": delta, "delta_lr_correlation": diff, "ffmpeg_tp_dbtp": _ffmpeg_peak(dst),
               "delivery_gates": gates}
        for key in ("lr_corr_clean", "lr_corr_degraded", "lr_corr_candidate", "ild_drift_vs_clean_db",
                    "band_shape_rms_vs_clean_db", "phase_coherence_drift_vs_clean",
                    "ipd_error_mean_deg", "itd_drift_samples", "pre_echo_rise_db", "quiet_tail_rms_drift_db"):
            row[key] = metrics.get(key)
        summary["tracks"].append(row)
    (out / "v4-stereo.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if (any(not r["delivery_gates"]["passed"] for r in summary["tracks"])
            or any(r["delta_sdr_db"] <= 0 for r in summary["tracks"] if r["damaged_samples"])
            or summary["new_edge_clicks"] or summary["boundaries"] != 11):
        raise ValueError("stereo regression, inspect v4-stereo.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--extended-declip", action="store_true")
    print(json.dumps(validate(**vars(parser.parse_args())), indent=2, allow_nan=False))
