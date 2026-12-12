#!/usr/bin/env python3
"""Opt-in live controls only. Run from the checkout with python -m research.v4_validate."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.corpus_synth import _clean_music_signal
from rnext.album.critic import MAX_USD_MICRO, NativeCritic, worst_delta_pair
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
    critic = NativeCritic(state, SCOPE, MAX_USD_MICRO)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", choices=("controls", "restoration"), required=True)
    args = parser.parse_args()
    with State(ROOT) as state, exclusive(ROOT / "validate.lock"):
        result = native(state, restoration=args.native == "restoration")
        report = json.dumps(result, indent=2, allow_nan=False)
        (ROOT / (args.native + ".json")).write_text(report + "\n")
        print(report)
        return int(any(row["critic"]["status"] != "native" for row in result["controls"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
