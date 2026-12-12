"""Optional CPU-only neural smoke test, independent of the public master benchmark.

Run with one CPU thread and a local PyTorch installation. No model assets,
credentials, worker or external data are required. Each row is one JSON object.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.bench_declipping import reconstruction_metrics
from research.corpus_synth import _clean_music_signal
from research.v4_validate import RATE, controls
from rnext.dsp.mastering import DEFAULT_ITERATIONS, EXTENDED_ITERATIONS
from rnext.dsp.neural import self_supervised


def signals():
    """Recreate the Colab PCM24 controls and eight independently seeded variants."""
    x = controls()[0][:4*RATE]
    clean = (np.rint(x*8388608)/8388608).astype("f")
    yield "clean", clean, clean
    yield "clipped", clean, (np.rint(x.clip(-.29, .29)*8388608)/8388608).astype("f")
    for seed in (628, 2301, 86158, 9775):
        clean = np.rint(_clean_music_signal(seed, RATE, 4, percussive=True)*.8*8388608)/8388608
        for threshold in (.19, .285):
            clipped = np.rint(clean.clip(-threshold, threshold)*8388608)/8388608
            yield f"{seed}_{threshold}", clean, clipped


def compare_solver(x, y, info, clean, *, iterations=DEFAULT_ITERATIONS):
    """Replay the learned-vs-DSP selector with a CPU-generated PCM24 worker file."""
    from rnext.album.quality import _select_learned
    from rnext.cloud.colab_worker import write_flac24
    from rnext.dsp.contour import true_peak_dbfs
    from rnext.dsp.mastering import propose

    dsp, mask, _ = propose(x, RATE, bits=24, iterations=iterations)
    gain_db = min(0., -1.06 - true_peak_dbfs(y, RATE))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "control.flac"
        write_flac24(path, y * 10**(gain_db/20), RATE)
        chosen, decision = _select_learned(x, mask, RATE, path, {"neural_declip": info}, gain_db,
                                           iterations=iterations)
    # Neither selection nor training sees the clean target. Only score after selection.
    selected = dsp if chosen is None else chosen
    return {**decision, "dsp_sdr_db": reconstruction_metrics(clean, dsp)["scale_aligned_sdr_db"],
            "selected_sdr_db": reconstruction_metrics(clean, selected)["scale_aligned_sdr_db"]}


def run(torch, *, compare=False, extended_declip=False):
    """Train on each input independently, using the reference only for final scoring."""
    torch.set_num_threads(1)
    for label, clean, x in signals():
        y, info = self_supervised(x, RATE, torch, "cpu")
        if label == "clean" and not np.array_equal(x, y):
            raise ValueError("changed clean control")
        row = {"name": label, "torch": torch.__version__,
               "before": reconstruction_metrics(clean, x)["scale_aligned_sdr_db"],
               "after": reconstruction_metrics(clean, y)["scale_aligned_sdr_db"],
               "identical": np.array_equal(x, y), "validation": info}
        if compare and label != "clean":
            iterations = EXTENDED_ITERATIONS if extended_declip else DEFAULT_ITERATIONS
            row["selector"] = compare_solver(x, y, info, clean, iterations=iterations)
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-solver", action="store_true", help="also test the album selection gate")
    parser.add_argument("--extended-declip", action="store_true")
    args = parser.parse_args()
    if args.extended_declip and not args.compare_solver:
        parser.error("--extended-declip needs --compare-solver")
    import torch
    for row in run(torch, compare=args.compare_solver, extended_declip=args.extended_declip):
        print(json.dumps(row, allow_nan=False), flush=True)
