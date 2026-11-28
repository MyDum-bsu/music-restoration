#!/usr/bin/env python3
"""Restore and publish an album entirely on the worker.

    MR_WORK_DIR="$HOME/music-work" python3 scripts/cloud_restore_album.py --gdrive-in Album
    python3 scripts/cloud_restore_album.py --local-in 'My Album' --work-dir music-work

Exactly one intake: --gdrive-in ALBUM (or its full intake URI), --local-in DIR,
--torrent FILE or --magnet URI. Use --album to override the output album ID.
Supply numbered FLAC or 16/24-bit PCM WAV tracks (flat, or orig/ with optional
masters/<alias>/). Editions must be time-aligned. Requires ffmpeg, ffprobe,
flac, rclone and, only for BitTorrent, aria2c or transmission-cli. Existing
runs are not reused. Inspect failed local runs before retrying under a new ID.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rnext import workspace
from rnext.cloud import drive, torrent_intake
from rnext.cloud.metrics import sha256_file
from rnext.dsp import album_profiler
from scripts import abx_pack, eval_vs_masters as arena, listen_pack, restore_safe


CANDIDATE = 'ours_cpu_v3'


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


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
            codec = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0',
                                    '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', str(p)],
                                   capture_output=True, text=True, check=True).stdout.strip()
            if codec not in ('pcm_s16le', 'pcm_s24le'):
                raise ValueError(f'expected PCM16/24 WAV, found {codec}: {p}')
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-i', str(p),
                            '-map', '0:a:0', '-c:a', 'flac', str(out)], check=True)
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
        excerpts = {}
        for i, (alias, p) in enumerate(paths.items()):
            clip = scratch / f'{item_id}-{i}.wav'
            # Standardize channel layout, rate and tags *before* blind labeling.
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-ss', str(start),
                            '-i', str(p), '-t', str(seconds), '-map', '0:a:0', '-map_metadata', '-1',
                            '-ac', '2', '-ar', '48000', '-c:a', 'pcm_f32le', str(clip)], check=True)
            excerpts[alias] = clip
        target = listen_pack.common_lufs(excerpts, target)
        trials.append((item_id, n, start, excerpts))

    items, answers = [], {}
    for item_id, n, start, excerpts in trials:
        item = listen_pack.build_item(item_id, excerpts, scratch, target, rng)
        # Compressed sizes would reveal X without listening. Deliver tag-free
        # PCM24 of exactly the same length, including for short singles.
        clips = {label: arena.decode_pcm(scratch / Path(info['file']).name)[0]
                 for label, info in item['files'].items()}
        frames = min(map(len, clips.values()))
        files = {}
        for label, pcm in clips.items():
            files[label] = f'audio/{item_id}_{label}.wav'
            abx_pack.write_pcm24(out / files[label], pcm[:frames])
        answer = rng.choice(['A', 'B'])
        files['X'] = f'audio/{item_id}_X.wav'
        shutil.copyfile(out / files[answer], out / files['X'])
        items.append({'id': item_id, 'files': files, 'matched_lufs': item['matched_lufs']})
        answers[item_id] = {'track': n, 'start_s': start, 'labels': item['labels'], 'X': answer}
    write_json(out / 'pack.json', {'items': items})
    private = out.parent / 'private'
    private.mkdir()
    write_json(private / 'answer_key.json', answers)


def process_album(run, album, scratch):
    from scripts import spectrum_report

    orig, restored = run / 'orig', run / 'restored'
    masters = {p.name: p for p in sorted((run / 'masters').glob('*'))}
    if set(masters) & {'orig', 'original', 'restored', CANDIDATE} or any('=' in k for k in masters):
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

    release = {'release': album, 'candidates': {CANDIDATE: 'restored'}}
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
                 runner=subprocess.run, downloader=None):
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
    args = parser.parse_args(argv)
    kind, source = next((key, value) for key, value in [('gdrive', args.gdrive_in),
                        ('torrent', args.torrent), ('magnet', args.magnet), ('local', args.local_in)]
                        if value is not None)
    try:
        run = run_pipeline(kind, source, album=args.album, work_dir=args.work_dir)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, arena.EvalError) as exc:
        parser.exit(1, f'cloud_restore_album: {exc}\n')
    print(f'Verified {run} -> {drive.build_remote_uri("runs/" + run.name)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
