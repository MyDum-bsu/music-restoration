"""Optional CPU-only neural smoke test, independent of the public master benchmark.

Run with one CPU thread and a local PyTorch installation. No model assets,
credentials, worker or external data are required. Each row is one JSON object.
"""
from __future__ import annotations

import json

import numpy as np

from research.bench_declipping import reconstruction_metrics
from research.corpus_synth import _clean_music_signal
from research.v4_validate import RATE, controls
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


def run(torch):
    """Train on each input independently, using the reference only for final scoring."""
    torch.set_num_threads(1)
    for label, clean, x in signals():
        y, info = self_supervised(x, RATE, torch, "cpu")
        if label == "clean" and not np.array_equal(x, y):
            raise ValueError("changed clean control")
        yield {"name": label, "torch": torch.__version__,
               "before": reconstruction_metrics(clean, x)["scale_aligned_sdr_db"],
               "after": reconstruction_metrics(clean, y)["scale_aligned_sdr_db"],
               "identical": np.array_equal(x, y), "validation": info}


if __name__ == "__main__":
    import torch
    for row in run(torch):
        print(json.dumps(row, allow_nan=False), flush=True)
