#!/usr/bin/env python3
"""Make a blind listening pack from an eval_vs_masters arena manifest.

  python3 scripts/abx_pack.py --manifest album.json --out pack [--tracks 3|4]

Picks tracks spread across the matched track list. For each track, use the
highest-energy 30 s of the first selected reference (1 s hops) and cut the
same time interval on every side. Inputs must be time-aligned editions.
Use --sides REF1 REF2 CPU GPU to choose from a larger arena. Labels shuffle
independently per track; use --seed only for reproducible/private experiments.
Share pack.json and audio/, NOT answer_key.json. Outputs have uniform PCM
format, length and no source tags. Matching uses static gain, never a limiter.
PCM WAV packs run without ffmpeg/ffprobe; compressed inputs need the codec tools.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import resample_poly

if __package__:
    from . import eval_vs_masters as arena
else:
    import eval_vs_masters as arena
from rnext import features as F
from rnext.dsp.album_profiler import integrated_lufs
from rnext.dsp.contour import true_peak_dbfs

SECONDS = 30
RATE = 48000


def climax(path, duration):
    """Maximum 30-second energy on a one-second grid inside common duration."""
    x, sr = arena.decode_pcm(path, stereo=True)
    seconds = min(len(x) // sr, int(duration))
    if seconds < SECONDS:
        raise ValueError(f"{path}: less than {SECONDS} seconds of common audio")
    blocks = x[:seconds * sr].reshape(seconds, sr, -1)
    energy = np.einsum('ijk,ijk->i', blocks, blocks, dtype=np.float64)
    return int(np.argmax(np.convolve(energy, np.ones(SECONDS), mode='valid')))


def duration_seconds(path):
    if path.suffix.lower() == '.wav':
        try:
            with wave.open(str(path), 'rb') as src:
                return src.getnframes() / src.getframerate()
        except wave.Error:  # e.g. IEEE float WAV unsupported by stdlib wave
            x, sr = arena.decode_pcm(path)
            return len(x) / sr
    return F.ffprobe_audio(str(path))['dur']


def loudness(x, path):
    value = integrated_lufs(x, RATE)
    if value is None or not math.isfinite(value):
        raise ValueError(f'{path}: unmeasurable excerpt')
    return value


def write_pcm24(path, x):
    """Write a tag-free stereo WAV, with exactly three little-endian bytes per sample."""
    samples = np.rint(x * (1 << 23))
    if samples.max() >= 1 << 23 or samples.min() < -(1 << 23):
        raise ValueError(f'{path}: would clip the listening excerpt')
    packed = samples.astype('<i4').view(np.uint8).reshape(-1, 4)[:, :3]
    with wave.open(str(path), 'wb') as out:
        out.setparams((2, 3, RATE, len(x), 'NONE', 'not compressed'))
        out.writeframes(packed.tobytes())


def read_excerpt(path, start):
    """Read the same aligned interval at the delivery rate in both passes."""
    x, sr = arena.decode_pcm(path, start, SECONDS, stereo=True)
    if len(x) != SECONDS * sr:
        raise ValueError(f'{path}: incomplete excerpt at {start}s')
    if sr != RATE:
        gcd = math.gcd(sr, RATE)
        x = resample_poly(x, RATE // gcd, sr // gcd, axis=0)
    return x


def prepare_item(variants, start, rng):
    names = list(variants)
    rng.shuffle(names)
    key = dict(zip('ABCD', names))
    measurements = {}
    for label, name in key.items():
        path = variants[name]
        x = read_excerpt(path, start)
        measurements[label] = path, loudness(x, path), true_peak_dbfs(x, RATE)
    return measurements, key


def render_item(root, item_id, start, measurements, target):
    files = {}
    for label, (path, i, tp) in measurements.items():
        x = read_excerpt(path, start)
        rel = f'audio/{item_id}_{label}.wav'
        dst = root / rel
        gain = target - i
        # Absolute gating near -70 LUFS can change the integrated block set.
        # Measure the encoded file; correct once or reject the whole pack.
        for _ in range(2):
            if gain + tp > -0.1:
                raise ValueError(f'{item_id}/{label}: insufficient true peak headroom')
            write_pcm24(dst, x * 10 ** (gain / 20))
            encoded, _ = arena.decode_pcm(dst)
            actual = loudness(encoded, dst)
            if abs(actual - target) <= 0.050001:
                break
            gain += target - actual
        else:
            raise ValueError(f'{item_id}/{label}: {actual} LUFS, target {target:.2f}')
        files[label] = rel
    return {'id': item_id, 'files': files, 'matched_lufs': target}


def build_pack(manifest, out, count=3, sides=None, target=-20., seed=None):
    """Generate in a staging directory; do not publish a partial or stale key."""
    if not math.isfinite(target) or count not in (3, 4):
        raise ValueError('expected a finite loudness target and 3 or 4 tracks')
    _, plans = arena.load_manifest(manifest)
    eligible = []
    for plan in plans:
        names = sides or [*plan['masters'], *plan['candidates']]
        if sides is None and len(names) < 4 and 'orig' in plan['sides']:
            names = [*names, 'orig']
        if (len(names) not in (3, 4) or len(set(names)) != len(names)
                or set(names) - plan['sides'].keys()):
            raise ValueError(f"{plan['release']}: select 3 or 4 distinct manifest aliases with --sides")
        indexes = {s: arena.index_side(plan['sides'][s], s, plan['release']) for s in names}
        for n in sorted(set.intersection(*(set(idx) for idx in indexes.values()))):
            variants = {s: idx[n] for s, idx in indexes.items()}
            duration = min(duration_seconds(p) for p in variants.values())
            if duration >= SECONDS:
                ref = next((s for s in names if s in plan['masters']), names[0])
                eligible.append((plan['release'], n, variants, variants[ref], duration))
    if count > len(eligible):
        raise ValueError(f'need {count} matched tracks of at least {SECONDS}s; found {len(eligible)}')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f'output must be new or empty: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / 'pack'
        (root / 'audio').mkdir(parents=True)
        # Only stage deliverables. Retain paths, offsets and levels across the
        # pack-wide headroom pass, not a second (float PCM) copy of the pack.
        plans_to_render, key = [], {}
        for index in np.linspace(0, len(eligible) - 1, count).round().astype(int):
            release, n, variants, ref, duration = eligible[index]
            start = climax(ref, duration)
            item_id = f'item{len(key) + 1:02}'
            stats, labels = prepare_item(variants, start, rng)
            plans_to_render.append((item_id, start, stats))
            key[item_id] = {'release': release, 'track': n, 'start_s': start, 'labels': labels}
            # One feasible target for the entire pack, not separate peak clamps.
            target = min(target, *(i - tp - 1.1 for _, i, tp in stats.values()))
        items = [render_item(root, item_id, start, stats, target)
                 for item_id, start, stats in plans_to_render]
        for filename, payload in [('pack.json', {'items': items}), ('answer_key.json', key)]:
            (root / filename).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
                                         encoding='utf-8')
        root.rename(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--out', '--out-dir', type=Path, required=True)
    ap.add_argument('--tracks', type=int, choices=(3, 4), default=3)
    ap.add_argument('--sides', nargs='+', metavar='ALIAS')
    ap.add_argument('--target-lufs', type=float, default=-20.)
    ap.add_argument('--seed', type=int)
    args = ap.parse_args(argv)
    try:
        build_pack(args.manifest, args.out, args.tracks, args.sides, args.target_lufs, args.seed)
    except (arena.EvalError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f'abx_pack: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
