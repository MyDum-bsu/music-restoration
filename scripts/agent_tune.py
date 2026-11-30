#!/usr/bin/env python3
"""Tune cascade-v3 recipes on native-rate climax excerpts, then deliver one album.

    python3 scripts/agent_tune.py --src orig/ --out tuned/ --rounds 3 --workers 2
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rnext import features as F
from rnext.dsp import album_profiler as profiler
from rnext.dsp.cascade_v3 import Recipe, album_plan, finish_track, prepare_track
from rnext.dsp.multiband_expand import ANCHOR_DB
from scripts import restore_safe


@dataclass(frozen=True)
class Metrics:
    dr_gain: float
    crest_gain: float
    anchor_db: float
    phase_drift: float
    pumping_db: float
    tp_dbfs: float
    spikes: int
    clips: int

    def safe(self, ceiling):
        return (all(np.isfinite(v) for v in asdict(self).values()) and
                self.clips == self.spikes == 0 and self.tp_dbfs <= ceiling and
                self.anchor_db <= ANCHOR_DB and self.phase_drift <= .08 and self.pumping_db <= 2.)

    def score(self):
        return self.dr_gain + .5*self.crest_gain - self.anchor_db - 4*self.phase_drift - self.pumping_db


def block_stats(x, sr):
    """100-ms energy, L/R correlation and side/(mid+side) energy fraction."""
    hop = round(.1 * sr)
    starts = np.arange(0, len(x), hop)
    power = np.add.reduceat(np.square(x, dtype=np.float64), starts, axis=0)
    total = power.sum(axis=1)
    energy = total / (x.shape[1] * np.minimum(hop, len(x)-starts))
    if x.shape[1] == 1:
        return energy, np.zeros_like(energy), np.zeros_like(energy)
    cross = np.add.reduceat(x[:, 0].astype(np.float64) * x[:, 1], starts)
    corr = cross / np.maximum(np.sqrt(power[:, 0] * power[:, 1]), 1e-24)
    side = .5 - cross / np.maximum(total, 1e-24)
    return energy, corr, side


def measure(x, y, sr, profile, qc):
    src, corr, side = block_stats(x, sr)
    dst, out_corr, out_side = block_stats(y, sr)
    active = src > max(1e-12, src.max()*1e-6)
    phase = np.maximum(abs(out_corr-corr), abs(out_side-side))[active]
    # Rapid changes in the *relative* RMS envelope, not intended source dynamics
    # or the constant attenuation applied to the whole album.
    gain = 10*np.log10(np.maximum(dst, 1e-24) / np.maximum(src, 1e-24))
    jumps = abs(np.diff(gain))[active[:-1] & active[1:]]
    return Metrics(dr_gain=qc['dr']-profile['dr'], crest_gain=qc['crest_db']-profile['crest_db'],
                   anchor_db=qc['max_spectral_drift_db'], phase_drift=float(phase.max(initial=0)),
                   pumping_db=float(np.percentile(jumps, 95)) if jumps.size else 0.,
                   tp_dbfs=qc['tp_dbfs'], spikes=qc['spikes'], clips=int(np.count_nonzero(abs(y) >= 1)))


def climax_start(x, sr):
    """Earliest highest-energy complete 30 s on a one-second grid (sample offset)."""
    seconds = len(x) // sr
    if seconds <= 30:
        return 0
    blocks = x[:seconds*sr].reshape(seconds, sr, -1)
    energy = np.einsum('ijk,ijk->i', blocks, blocks, dtype=np.float64)
    return sr * int(np.argmax(np.convolve(energy, np.ones(30), mode='valid')))


def diagnose(files):
    """Profile whole files one at a time; retain only one climax per problem class."""
    profiles, clips = {}, {}
    for file in files:
        info, digest, x, sr = restore_safe._read_source(file)
        bits = info['bps']
        if not 1 <= bits <= 24:
            raise ValueError(f'{file}: expected FLAC of at most 24 bits')
        row = profiler.profile_track(x, sr, bits)
        profiles[file.name] = dict(row, sha256=digest)
        mode = row['classification']
        if mode not in clips or row['dr'] < profiles[clips[mode][0]]['dr']:
            start = climax_start(x, sr)
            clips[mode] = (file.name, x[start:start+30*sr].copy(), sr, bits, start)
    return {**profiler.release_summary(profiles.values()), 'tracks': profiles}, list(clips.values())


def candidates(profile):
    """Seed a control and two treatments, pinning modes to full-track diagnoses."""
    mode = profile['classification']
    overrides = {n: {'mode': r['classification']} for n, r in profile['tracks'].items()
                 if r['classification'] != mode}
    base = Recipe(mode=mode, track_overrides=overrides)
    identity = Recipe(mode='clean_passthrough')
    if base == identity:
        # Test repair-only alternatives; never force expansion on a clean album.
        base = replace(base, mode='declip_preserve')
    dynamic = any(r['classification'] in ('gentle_dynamics', 'cascade_loudness_war')
                  for r in profile['tracks'].values())
    second = replace(base, strength=.5) if dynamic else replace(base, declip_engine='sspew')
    return [identity, second, base]


def refine(winner, step, seeds):
    """Generate bounded strength neighbors only for routes that use strength."""
    base = seeds[-1] if winner == seeds[0] else winner
    if any(o.get('mode', base.mode) in ('gentle_dynamics', 'cascade_loudness_war')
           for o in [{}, *base.track_overrides.values()]):
        center = 0. if winner == seeds[0] else winner.strength
        delta = .25 / (2**step)
        return [replace(base, strength=s) for s in (center-delta, center+delta) if 0 < s <= 1.5]
    # For repair-only albums strength has no effect. Both engines were tested.
    return []


def preview(recipe, clips):
    """Render the same excerpts with one common preview gain and measure each."""
    prepared = [prepare_track(n, x, sr, recipe, bits) for n, x, sr, bits, _ in clips]
    plan = album_plan({clip[0]: row for clip, (_, row) in zip(clips, prepared)}, recipe)
    results = []
    for (_, x, sr, _, _), (pcm, row) in zip(clips, prepared):
        y = finish_track(pcm, sr, row, plan)
        results.append(measure(x, y, sr, row['profile'], row['qc']))
    return results


def search(seeds, evaluate, mutations, *, rounds, workers):
    """Ordered parallel batches. QC is a per-track veto, never a weighted vote."""
    if rounds < 0 or workers < 1 or not seeds:
        raise ValueError('expected seeds, nonnegative refinement rounds and positive workers')

    def trial(recipe):
        try:
            metrics = evaluate(recipe)
        except ValueError as exc:  # A cascade QC rejection is local to this recipe.
            return {'recipe': asdict(recipe), 'score': None, 'rejection': str(exc)}
        safe = metrics and all(m.safe(recipe.ceiling_dbtp) for m in metrics)
        # Do not serialize NaN/Inf from an invalid measurement.
        rows = [{k: v if np.isfinite(v) else None for k, v in asdict(m).items()} for m in metrics]
        return {'recipe': asdict(recipe), 'metrics': rows,
                'score': float(np.mean([m.score() for m in metrics])) if safe else None}

    winner, score, history, seen = None, None, [], set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(rounds+1):
            recipes = seeds if i == 0 else mutations(winner, i-1)
            batch = []
            for recipe in recipes:
                key = recipe.to_json()
                if key not in seen:
                    seen.add(key)
                    batch.append(recipe)
            if not recipes:
                break
            trials = list(pool.map(trial, batch))
            for r, t in zip(batch, trials):
                if t['score'] is not None and (score is None or t['score'] > score + 1e-9):
                    winner, score = r, t['score']
            if winner is None:
                raise ValueError('no safe preview candidate')
            history.append({'trials': trials, 'winner': asdict(winner), 'score': score})
    return winner, history


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def deliver(src, out, root, recipe, profile, workers):
    recipe_file = root/'best_recipe.json'
    recipe_file.write_text(recipe.to_json()+'\n', encoding='utf-8')
    restored = root/'restored'
    rows = restore_safe.restore_album(src, restored, recipe=recipe_file, cascade_v3=True, workers=workers)
    if {Path(r['source']).name for r in rows} != profile['tracks'].keys():
        raise ValueError('album track list changed during tuning')
    for row in rows:
        source = Path(row['source'])
        result = restored/source.name
        if row['source_sha256'] != profile['tracks'][source.name]['sha256']:
            raise ValueError(f'{source}: source changed during tuning')
        x, sr = F.decode_f32(source, strict=True, channels=None)
        if row['status'] == 'kept_original' and row['source_format']['bps'] != 24:
            # v3 normally copies passthrough files. Widen losslessly, without dither.
            wide = root/'wide.flac'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(result),
                            '-map', '0:a:0', '-c:a', 'flac', '-sample_fmt', 's32', str(wide)], check=True)
            wide.replace(result)
            row.update(status='lossless_24bit_repack', output_sha256=restore_safe._sha256(result))
        y, rate = F.decode_f32(result, strict=True, channels=None)
        if sr != rate or x.shape != y.shape or F.ffprobe_audio(result)['bps'] != 24:
            raise ValueError(f'{result}: invalid delivery format')
        if row['status'] == 'lossless_24bit_repack' and not np.array_equal(x, y):
            raise ValueError(f'{result}: repack changed PCM')
        # For repacks QC is still exact: the decoded PCM is bit-identical.
        metrics = measure(x, y, sr, row['profile'], row['delivery_qc'])
        if not metrics.safe(recipe.ceiling_dbtp):
            raise ValueError(f'{result}: full-track QC rejected {metrics}')
        row.update(tuning_metrics=asdict(metrics), output=str(out/'restored'/source.name))
    write_json(restored/'report.json', rows)


def tune_album(src_dir, out_dir, *, rounds=3, workers=2):
    src, out = Path(src_dir).resolve(), Path(out_dir).resolve()
    if workers < 1 or not 0 <= rounds <= 12:
        raise ValueError('expected workers >= 1 and rounds in [0, 12]')
    files = [src] if src.is_file() else sorted(src.glob('*.flac'))
    if src.is_dir() and any(p.parent != src or p.suffix != '.flac' for p in src.rglob('*')
                            if p.suffix.lower() in ('.flac', '.wav')):
        raise ValueError('expected flat .flac tracks; split discs or adapt WAV before tuning')
    if not files or any(not p.is_file() or p.suffix.lower() != '.flac' for p in files):
        raise ValueError('expected a FLAC file or a flat directory of FLAC tracks')
    if out.is_relative_to(src) or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
        raise ValueError('output must be new or empty and outside the source')
    profile, clips = diagnose(files)
    seeds = candidates(profile)
    recipe, history = search(seeds, lambda r: preview(r, clips), lambda r, i: refine(r, i, seeds),
                             rounds=rounds, workers=workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)/'release'
        root.mkdir()
        previews = [{'track': n, 'start_frame': start, 'frames': len(x)}
                    for n, x, _, _, start in clips]
        summary = {'profile': profile, 'rounds': history, 'previews': previews,
                   'recipe': json.loads(recipe.to_json()), 'tracks': len(files)}
        write_json(root/'tuning.json', summary)
        deliver(src, out, root, recipe, profile, workers)
        root.rename(out)
    return summary, out/'best_recipe.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', required=True, help='worker-local FLAC file or flat track directory')
    parser.add_argument('--out', required=True, help='new or empty run directory outside the source')
    parser.add_argument('--rounds', type=int, default=3, help='refinements after seed ranking (0–12)')
    parser.add_argument('--workers', type=int, default=2, help='parallel preview candidates or full tracks')
    try:
        args = parser.parse_args(argv)
        tune_album(args.src, args.out, rounds=args.rounds, workers=args.workers)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f'agent_tune: {exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
