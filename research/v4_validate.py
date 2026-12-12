#!/usr/bin/env python3
"""Opt-in live controls only. Run from the checkout with python -m research.v4_validate."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.corpus_synth import _clean_music_signal
from rnext.album.critic import NativeCritic, worst_delta_pair
from rnext.album.store import State, exclusive

RATE = 44100
SCOPE = "v4-controls"
ROOT = Path(__file__).resolve().parents[1] / "out/v4-validation"


def controls():
    """One deterministic negative control and one deliberately damaged stereo signal."""
    clean = _clean_music_signal(9247, RATE, 18, percussive=True) * .76
    t = np.arange(len(clean)) / RATE
    tone = np.sin(2*np.pi*5620*t + 14*np.sin(2*np.pi*2*t))
    damage = (.09 * tone * np.minimum(1., np.maximum(0., np.minimum(t-6, 11-t)*30)))[:, None]
    return clean, clean + damage


def native(state, *, restoration=False):
    clean, damaged = controls()
    critic = NativeCritic(state, SCOPE, 500_000)
    pairs = {"unchanged": (clean, clean.copy()), "metallic": (clean, damaged)}
    if restoration:
        from rnext.dsp.mastering import restore
        clipped = clean.clip(-.29, .29)
        candidate, _ = restore(clipped, RATE, bits=24)
        pairs = {"reconstructed": (clipped, candidate)}
    rows = {}
    for name, (a, b) in pairs.items():
        pair = worst_delta_pair(a, b, RATE)
        result = critic.listen(name, pair)
        rows[name] = {"excerpt": pair.info, "critic": result}
        if result["status"] != "native":
            break
    return {"controls": rows, "spent_or_reserved_usd_micro": state.spent(SCOPE, "USD")}


def gpu(state):
    """Submit a clean control and a hard-clipped copy to the same T4 session."""
    from research.bench_declipping import reconstruction_metrics
    from rnext.album.gpu import run_neural, MAX_CU_MICRO
    from rnext.cloud.colab_worker import write_flac24
    from rnext.features import decode_f32

    src, dst = ROOT / "colab-input", ROOT / "colab-output"
    src.mkdir(exist_ok=True)
    clean = controls()[0][:4*RATE]
    original = {}
    for name, audio in (("clean.flac", clean), ("clipped.flac", clean.clip(-.29, .29))):
        path = src / name
        if not path.exists():
            write_flac24(path, audio, RATE)
        original[name], rate = decode_f32(str(path), strict=True, channels=None)
        if rate != RATE or not np.array_equal(original[name], np.rint(audio*8388608)/8388608):
            raise ValueError("invalid validation source")
    if set(src.iterdir()) != {src / k for k in original}:
        raise ValueError("unexpected control files")
    result = run_neural(state, SCOPE, src, dst, MAX_CU_MICRO)
    if result["status"] == "gpu":
        for name in original:
            y, rate = decode_f32(str(dst / name), strict=True, channels=None)
            if rate != RATE or y.shape != clean.shape:
                raise ValueError("GPU output misaligned")
            if name == "clean.flac":
                result["clean_bit_exact"] = bool(np.array_equal(original[name], y))
            else:
                for key, pcm in (("before", original[name]), ("after", y)):
                    result[key] = reconstruction_metrics(original["clean.flac"], pcm)
    result["spent_or_reserved_cu_micro"] = state.spent(SCOPE, "CU")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--native", choices=("controls", "restoration"))
    mode.add_argument("--colab", action="store_true")
    parser.add_argument("--state-dir", type=Path, help="separate native validation ledger and receipts")
    args = parser.parse_args()
    if args.colab and args.state_dir:
        parser.error("--state-dir requires --native")
    root = args.state_dir or ROOT
    with State(root) as state, exclusive(root / "validate.lock"):
        if args.colab:
            result = gpu(state)
            success = result["status"] == "gpu" and result["clean_bit_exact"]
        else:
            result = native(state, restoration=args.native == "restoration")
            success = all(row["critic"]["status"] == "native" for row in result["controls"].values())
        report = json.dumps(result, indent=2, allow_nan=False)
        (root / ((args.native or "colab") + ".json")).write_text(report + "\n")
        print(report)
        return int(not success)


if __name__ == "__main__":
    raise SystemExit(main())
