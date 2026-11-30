#!/usr/bin/env python3
"""Restore and publish an album entirely on the worker.

    MR_WORK_DIR="$HOME/music-work" python3 scripts/cloud_restore_album.py --gdrive-in Album
    python3 scripts/cloud_restore_album.py --local-in 'My Album' --work-dir music-work

Exactly one intake: --gdrive-in ALBUM (or its full intake URI), --local-in DIR,
--torrent FILE or --magnet URI. Use --album to override the output album ID.
Add --gpu-stem [htdemucs_ft|bs_roformer|both] to run stem-aware Arena candidates on
isolated Colab GPU VMs (requires authenticated colab CLI; consumes Compute Units).
Add --tune to tune a second CPU cascade candidate.
Supply numbered FLAC or 16/24-bit PCM WAV tracks (flat, or orig/ with optional
masters/<alias>/). Editions must be time-aligned. Requires ffmpeg, ffprobe,
flac, rclone and, only for BitTorrent, aria2c or transmission-cli. Existing
runs are not reused. Inspect failed local runs before retrying under a new ID.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import string
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rnext import workspace
from rnext.cloud import colab_runner, drive, torrent_intake
from rnext.cloud.metrics import sha256_file
from rnext.dsp import album_profiler
from scripts import abx_pack, agent_tune, eval_vs_masters as arena, restore_safe


CANDIDATE = 'ours_cpu_v3'
TUNED_CANDIDATE = 'ours_tuned_v3'
GPU_CANDIDATE = 'ours_gpu_stem'
GPU_MODEL_TASKS = {'htdemucs_ft': 'demucs', 'bs_roformer': 'bs_roformer'}
GPU_MODEL_CANDIDATES = {'htdemucs_ft': 'ours_gpu_htdemucs', 'bs_roformer': 'ours_gpu_bs_roformer'}


def gpu_candidate_jobs(gpu_stem):
    """Map the CLI model selection to ordered Arena candidates and worker tasks."""
    if not gpu_stem:
        return []
    if gpu_stem == 'both':
        return [(GPU_MODEL_CANDIDATES[model], model) for model in GPU_MODEL_TASKS]
    if gpu_stem in GPU_MODEL_TASKS:
        # MR-COLAB-01 used one model-independent alias. Keep that manifest schema
        # for single-model runs; `both` needs the two unambiguous aliases.
        return [(GPU_CANDIDATE, gpu_stem)]
    raise ValueError(f'unknown GPU stem model: {gpu_stem}')


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def wav_to_flac(source, dest):
    """Encode PCM16/24 WAV as FLAC without changing its samples."""
    codec = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
                            '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', str(source)],
                           capture_output=True, text=True, check=True).stdout.strip()
    if codec not in ('pcm_s16le', 'pcm_s24le'):
        raise ValueError(f'expected PCM16/24 WAV, found {codec}: {source}')
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(source),
                    '-map', '0:a:0', '-c:a', 'flac', str(dest)], check=True)


def cascade_input(orig, scratch):
    """Adapt PCM WAV to the audited FLAC file pipeline; keep orig/ byte-exact."""
    tracks = sorted(orig.iterdir())
    if all(p.suffix == '.flac' for p in tracks):
        return orig
    scratch.mkdir()
    for p in tracks:
        out = scratch / p.with_suffix('.flac').name
        if out.exists():
            raise ValueError(f'conflicting input track names: {out.name}')
        if p.suffix.lower() == '.flac':
            os.link(p, out)
        else:
            wav_to_flac(p, out)
    return scratch


def blind_pack(variants, numbers, out, scratch):
    """Anonymous, level-matched listening items with a separate private answer key.

    Unlike a fixed-size reference arena, an intake can be a single or have no
    external master. Make one to three trials using only *real* available sides.
    """
    audio = out / 'audio'
    audio.mkdir(parents=True)
    rng = random.SystemRandom()
    trials = []
    target = -20.
    for item_number, n in enumerate(numbers, 1):
        item_id = f'item{item_number:02}'
        paths = {label: index[n] for label, index in variants.items()}
        duration = min(abx_pack.duration_seconds(p) for p in paths.values())
        seconds = min(duration, abx_pack.SECONDS)
        ref = next(iter(paths.values()))
        start = abx_pack.climax(ref, duration) if duration >= abx_pack.SECONDS else 0
        # Decode once per side; no subprocess transcoding or intermediate FLAC
        # is necessary to measure, level-match and deliver the PCM excerpts.
        aliases = list(paths)
        rng.shuffle(aliases)
        if len(aliases) > len(string.ascii_uppercase):
            raise ValueError('too many sides for one blind listening item')
        labels = dict(zip(string.ascii_uppercase, aliases))
        clips = {}
        for label, alias in labels.items():
            pcm, sr = arena.decode_pcm(paths[alias], start, seconds, stereo=True)
            if not pcm.size or abs(len(pcm) - round(seconds * sr)) > 2:
                raise ValueError(f'{paths[alias]}: incomplete listening excerpt')
            if sr != abx_pack.RATE:
                divisor = math.gcd(sr, abx_pack.RATE)
                pcm = resample_poly(pcm, abx_pack.RATE // divisor, sr // divisor, axis=0)
            clips[label] = pcm
        frames = min(map(len, clips.values()))
        levels = {}
        for label, pcm in clips.items():
            pcm = pcm[:frames]
            clip = scratch / f'{item_id}-{label}.npy'
            np.save(clip, pcm, allow_pickle=False)
            level = abx_pack.loudness(pcm, paths[labels[label]])
            peak = abx_pack.true_peak_dbfs(pcm, abx_pack.RATE)
            target = min(target, level - peak - 1.1)
            levels[label] = clip, level
        trials.append((item_id, n, start, labels, levels))

    items, answers = [], {}
    for item_id, n, start, labels, levels in trials:
        files = {}
        for label, (clip, level) in levels.items():
            files[label] = f'audio/{item_id}_{label}.wav'
            path = out / files[label]
            pcm = np.load(clip, allow_pickle=False)
            abx_pack.write_pcm24(path, pcm * 10 ** ((target - level) / 20))
            decoded, _ = arena.decode_pcm(path)
            if abs(abx_pack.loudness(decoded, path) - target) > .05:
                raise ValueError(f'{item_id}/{label}: delivered excerpt missed its LUFS target')
        answer = rng.choice(['A', 'B'])
        files['X'] = f'audio/{item_id}_X.wav'
        shutil.copyfile(out / files[answer], out / files['X'])
        items.append({'id': item_id, 'files': files, 'matched_lufs': target})
        answers[item_id] = {'track': n, 'start_s': start, 'labels': labels, 'X': answer}
    write_json(out / 'pack.json', {'items': items})
    private = out.parent / 'private'
    private.mkdir()
    write_json(private / 'answer_key.json', answers)


def process_album(run, album, scratch, *, gpu_stem=None, tune=False, runner=subprocess.run,
                  colab_auth='auto', colab_gpu='L4', min_cu=None, declip_before_stems=False):
    from scripts import spectrum_report

    orig, restored = run / 'orig', run / 'restored'
    gpu_jobs = gpu_candidate_jobs(gpu_stem)
    masters = {p.name: p for p in sorted((run / 'masters').glob('*'))}
    reserved = {'orig', 'original', 'restored', CANDIDATE, TUNED_CANDIDATE,
                GPU_CANDIDATE, *GPU_MODEL_CANDIDATES.values()}
    if set(masters) & reserved or any('=' in k for k in masters):
        raise ValueError('reserved or ambiguous master alias')
    sides = {'orig': orig, **masters}
    indexes = {k: arena.index_side(v, k, album) for k, v in sides.items()}
    common = sorted(set.intersection(*(set(i) for i in indexes.values())))
    if not common:
        raise ValueError('no numbered track matches across the input editions')
    selected = sorted({common[0], common[len(common) // 2], common[-1]})
    src = cascade_input(orig, scratch / 'flac')
    # Stage 1 of the file cascade already calls album_profiler.analyze_track at
    # the native rate/bit depth. Reuse those exact decisions, not a second decode.
    rows = restore_safe.restore_album(src, restored, cascade_v3=True, workers=8)
    input_names = {p.with_suffix('.flac').name: p.name for p in orig.iterdir()}
    profiles = {}
    for row in rows:
        input_file = Path(row['source'])
        original = orig / input_names[input_file.name]
        if original.suffix.lower() == '.wav':
            # Keep both container identities: QC used the lossless FLAC adapter,
            # but the evidence in orig/ is the byte-exact submitted WAV.
            row['cascade_input'] = {'name': input_file.name, 'sha256': row['source_sha256']}
            row['source_sha256'] = sha256_file(original)
        row['source'] = str(original.relative_to(run))
        row['output'] = str(Path(row['output']).relative_to(run))
        profiles[original.name] = row['profile']
    write_json(restored / 'report.json', rows)
    profile = album_profiler.release_summary(profiles.values())
    write_json(run / 'album_profile.json', {**profile, 'tracks': profiles})

    candidates = {CANDIDATE: 'restored'}
    tuned_audio = None
    if tune:
        # Tune the same lossless cascade input as the CPU v3 delivery. Keep the
        # complete tuning evidence (recipe, preview history and report) under
        # ours_tuned_v3/ and register only its restored audio as the Arena side.
        _, recipe_path = agent_tune.tune_album(src, run / TUNED_CANDIDATE)
        if recipe_path != run / TUNED_CANDIDATE / 'best_recipe.json' or not recipe_path.is_file():
            raise ValueError(f'tuning did not deliver its best recipe: {recipe_path}')
        tuned_audio = run / TUNED_CANDIDATE / 'restored'
        candidates[TUNED_CANDIDATE] = str(tuned_audio.relative_to(run))

    gpu_outputs = {}
    for candidate, model in gpu_jobs:
        gpu_out = run / candidate
        colab_runner.run_colab_job(colab_runner.ColabJobConfig(
            input_path=orig, out_dir=gpu_out, task=GPU_MODEL_TASKS[model], timeout_s=6 * 3600,
            gpu=colab_gpu, auth=colab_auth, min_cu=min_cu,
            extra_options={'declip_before_stems': True} if declip_before_stems else {},
        ), runner=runner)
        gpu_outputs[candidate] = gpu_out
        candidates[candidate] = gpu_out.name
    release = {'release': album, 'candidates': candidates}
    if masters:
        release.update(orig='orig', masters={k: str(p.relative_to(run)) for k, p in masters.items()})
    else:
        release['masters'] = {'source_baseline': 'orig'}  # not an independent restoration
    manifest = run / 'manifest.json'
    write_json(manifest, {'releases': [release]})
    data = arena.run_measurement(manifest)
    if not data['track_rows']:
        raise ValueError('arena found no matched tracks')
    arena_dir = run / 'arena'
    arena.write_arena(data, arena_dir, arena_dir / 'REPORT.md')

    spectra_args = ['--orig', str(src), '--restored', str(restored), '--out', str(run / 'spectra'),
                    '--tracks', ','.join(map(str, selected))]
    for name, path in masters.items():
        spectra_args.extend(['--master', f'{name}={path}'])
    if spectrum_report.main(spectra_args) != 0:
        raise ValueError('spectra generation failed')
    variants = {name: indexes[name] for name in list(masters)[:2]}
    variants['orig'] = indexes['orig']
    variants[CANDIDATE] = arena.index_side(restored, CANDIDATE, album)
    if tuned_audio is not None:
        variants[TUNED_CANDIDATE] = arena.index_side(tuned_audio, TUNED_CANDIDATE, album)
    for candidate, gpu_out in gpu_outputs.items():
        variants[candidate] = arena.index_side(gpu_out, candidate, album)
    blind_pack(variants, selected, run / 'abx', scratch)
    references = ', '.join(masters) or 'none (arena uses the original as its baseline)'
    (run / 'REPORT.md').write_text(
        f'# {album}\n\nCascade v3 (8 workers): {len(rows)} tracks; '
        f"album profile: {profile['classification']}.\n\nReferences: {references}. "
        f'{len(common)} matched tracks. Distances do not establish listening preference.\n\n'
        '- [Album profile](album_profile.json) · [Cascade decisions and delivery QC](restored/report.json)\n'
        '- [Arena comparison](arena/REPORT.md) · [Measurements](arena/summary.json)\n'
        '- [Spectra and overlays](spectra/index.md)\n'
        '- [Blind ABX](abx/pack.json): is X A or B? Share only `abx/`, not `private/`.\n',
        encoding='utf-8')


def run_pipeline(kind, source, *, album=None, work_dir=None, remote_base=None,
                 runner=subprocess.run, downloader=None, gpu_stem=None, tune=False,
                 colab_auth='auto', colab_gpu='L4', min_cu=None, declip_before_stems=False):
    """Intake, restore, evaluate, and verify one dated run; return its local path."""
    if not source:
        raise ValueError('empty intake source')
    if kind == 'gdrive':
        prefix = drive.build_remote_uri('intake', remote_base) + '/'
        source = source.rstrip('/')
        source = source[len(prefix):] if source.startswith(prefix) else source.removeprefix('intake/')
        default_name = drive.album_name(source)
    elif kind == 'magnet':
        params = parse_qs(urlsplit(source).query)
        default_name = (params.get('dn') or [params.get('xt', [''])[0].rsplit(':', 1)[-1]])[0]
    elif kind in ('torrent', 'local'):
        path = Path(source).expanduser().resolve()
        default_name = path.stem if kind == 'torrent' else path.name
    else:
        raise ValueError(f'unknown intake type: {kind}')
    album = drive.album_name(default_name if album is None else album)
    work = (Path(work_dir).expanduser() if work_dir else workspace.data_root()).resolve()
    run = work / 'runs' / f'{datetime.now(timezone.utc).date()}_{album}'
    if kind == 'local' and run.is_relative_to(path):
        raise ValueError('run directory must be outside local input')
    run.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=work) as temp:
        scratch = Path(temp)
        if kind == 'gdrive':
            with TemporaryDirectory(dir=scratch) as intake:
                drive.pull_album(source, Path(intake), remote_base=remote_base,
                                 dry_run=False, runner=runner)
                torrent_intake.stage_folder(Path(intake), run)
        else:
            torrent_intake.intake_album(source, run, kind=kind, downloader=downloader)
        if gpu_stem or tune:
            process_album(run, album, scratch, gpu_stem=gpu_stem, tune=tune, runner=runner,
                          colab_auth=colab_auth, colab_gpu=colab_gpu, min_cu=min_cu,
                          declip_before_stems=declip_before_stems)
        else:
            process_album(run, album, scratch)
    drive.push_album(run, remote_base=remote_base, dry_run=False, runner=runner)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ('gdrive-in', 'torrent', 'magnet', 'local-in'):
        group.add_argument('--' + flag)
    parser.add_argument('--album', help='single-component output album ID')
    parser.add_argument('--work-dir', type=Path, help='override MR_WORK_DIR')
    parser.add_argument('--gpu-stem', nargs='?', const='htdemucs_ft',
                        choices=('htdemucs_ft', 'bs_roformer', 'both'),
                        help='add Colab stem-aware Arena candidate(s) (default model: htdemucs_ft)')
    parser.add_argument('--tune', action='store_true',
                        help='tune cascade-v3 on climax previews and add the ours_tuned_v3 candidate')
    parser.add_argument('--colab-auth', choices=colab_runner.VALID_AUTHS, default='auto',
                        help="Colab CLI auth strategy; 'auto' uses MR_COLAB_AUTH, then the oauth2 "
                             "token cache, then adc (default: auto)")
    parser.add_argument('--colab-gpu', choices=colab_runner.VALID_GPUS, default=colab_runner.DEFAULT_GPU,
                        help=f'Colab GPU tier (default: {colab_runner.DEFAULT_GPU})')
    parser.add_argument('--min-cu', type=float, default=None,
                        help='fail before VM allocation unless the compute-unit balance is at least this value')
    parser.add_argument('--declip-before-stems', action='store_true',
                        help='repair hard clipping on the mix before stem separation')
    args = parser.parse_args(argv)
    if (args.min_cu is not None or args.declip_before_stems) and not args.gpu_stem:
        parser.error('--min-cu and --declip-before-stems require --gpu-stem')
    kind, source = next((key, value) for key, value in [('gdrive', args.gdrive_in),
                        ('torrent', args.torrent), ('magnet', args.magnet), ('local', args.local_in)]
                        if value is not None)
    try:
        run = run_pipeline(kind, source, album=args.album, work_dir=args.work_dir, gpu_stem=args.gpu_stem,
                           tune=args.tune, colab_auth=args.colab_auth, colab_gpu=args.colab_gpu,
                           min_cu=args.min_cu, declip_before_stems=args.declip_before_stems)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, arena.EvalError) as exc:
        parser.exit(1, f'cloud_restore_album: {exc}\n')
    print(f'Verified {run} -> {drive.build_remote_uri("runs/" + run.name)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
