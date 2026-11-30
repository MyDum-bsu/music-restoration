#!/usr/bin/env python3
"""Reproducible benchmark of CPU, tuned CPU, and Colab GPU stem candidates.

    python3 scripts/colab_benchmark.py --gdrive-bench 2026-11-27-audit
    python3 scripts/colab_benchmark.py --local-bench benchpack --execute

The default is a strict dry run: it validates local inputs and prints the run
plan without starting Colab, reading Drive, or writing a run directory. Passing
--execute is the explicit opt-in to Colab Compute Unit spend and Drive traffic.
A benchmark corpus has degraded audio in crushed_orig/ and optional references
in clean_ref/ and/or masters/<alias>/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rnext import workspace
from rnext.cloud import colab_runner, drive
from rnext.cloud import metrics as cloud_metrics
from scripts import agent_tune, cloud_restore_album as pipeline, eval_vs_masters as arena, restore_safe

blind_pack = pipeline.blind_pack

CANDIDATES = ('ours_cpu_v3', 'ours_tuned_v3', 'ours_gpu_htdemucs', 'ours_gpu_bs_roformer')
GPU_CANDIDATES = {'ours_gpu_htdemucs': ('htdemucs_ft', 'demucs'),
                  'ours_gpu_bs_roformer': ('bs_roformer', 'bs_roformer')}
CPU_CANDIDATES = ('ours_cpu_v3', 'ours_tuned_v3')
BENCH_INPUT = 'crushed_orig'
AUDIO_EXT = colab_runner.SUPPORTED_AUDIO_EXT


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8')


def parse_candidates(values) -> list[str]:
    """Parse comma- and/or whitespace-separated candidate names in a stable order."""
    if values is None:
        return list(CANDIDATES)
    if isinstance(values, str):
        values = [values]
    names = []
    for value in values:
        names.extend(part.strip() for part in str(value).split(','))
    names = [name for name in names if name]
    invalid = sorted(set(names) - set(CANDIDATES))
    if invalid:
        raise ValueError(f'unknown benchmark candidates: {invalid}; expected subset of {list(CANDIDATES)}')
    if not names:
        raise ValueError('at least one benchmark candidate is required')
    if len(set(names)) != len(names):
        raise ValueError('duplicate benchmark candidates')
    return [name for name in CANDIDATES if name in names]


def _audio_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in AUDIO_EXT)


def validate_benchmark_tree(root: Path) -> dict[str, Any]:
    """Validate corpus layout and reject symlinks, dotfiles, secrets, and empty sides."""
    root = Path(root).expanduser().resolve()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f'benchmark corpus must be a real directory: {root}')
    drive.assert_safe_local_path(root)
    for child in root.rglob('*'):
        if child.is_symlink():
            raise ValueError(f'benchmark corpus contains a symlink: {child.relative_to(root)}')

    crushed = root / BENCH_INPUT
    if not crushed.is_dir():
        raise ValueError(f'benchmark corpus is missing {BENCH_INPUT}/: {root}')
    direct_inputs = sorted(p for p in crushed.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXT)
    if not direct_inputs:
        raise ValueError(f'{crushed}: no degraded input audio files')
    nested = [p for p in _audio_files(crushed) if p.parent != crushed]
    if nested:
        raise ValueError(f'{crushed}: input audio must be flat for the separator workers')

    references = {}
    clean_ref = root / 'clean_ref'
    if clean_ref.exists():
        if not clean_ref.is_dir() or not _audio_files(clean_ref):
            raise ValueError(f'clean_ref must be a directory with reference audio: {clean_ref}')
        references['clean_ref'] = clean_ref
    masters_root = root / 'masters'
    if masters_root.exists():
        if not masters_root.is_dir():
            raise ValueError(f'masters must be a directory: {masters_root}')
        for alias_dir in sorted(p for p in masters_root.iterdir() if p.is_dir()):
            alias = drive.album_name(alias_dir.name)
            if alias in ('orig', BENCH_INPUT, *CANDIDATES):
                raise ValueError(f'reserved benchmark reference alias: {alias}')
            if not _audio_files(alias_dir):
                raise ValueError(f'master alias has no audio: {alias_dir}')
            if alias in references:
                raise ValueError(f'duplicate benchmark reference alias: {alias}')
            references[alias] = alias_dir
    return {'root': root, 'crushed_orig': crushed, 'references': references}


def _copy_tree(source: Path, dest: Path) -> None:
    shutil.copytree(source, dest, symlinks=False)


def stage_benchmark_tree(layout: dict[str, Any], run: Path) -> None:
    """Make the published run self-contained without mutating the source corpus."""
    _copy_tree(layout['crushed_orig'], run / BENCH_INPUT)
    references = layout['references']
    if 'clean_ref' in references:
        _copy_tree(references['clean_ref'], run / 'clean_ref')
    master_refs = [(alias, path) for alias, path in references.items() if alias != 'clean_ref']
    if master_refs:
        (run / 'masters').mkdir()
        for alias, source in master_refs:
            _copy_tree(source, run / 'masters' / alias)


def _pack_name(gdrive_bench, local_bench, pack_name) -> str:
    if pack_name:
        return drive.album_name(pack_name)
    if gdrive_bench:
        return drive.album_name(str(gdrive_bench))
    return drive.album_name(Path(local_bench).expanduser().resolve().name)


def _run_dir(work_dir, pack: str) -> Path:
    work = (Path(work_dir).expanduser() if work_dir else workspace.data_root()).resolve()
    stamp = datetime.now(timezone.utc).date().isoformat()
    return work / 'runs' / f'{stamp}_bench_{pack}'


def _mean_numeric(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    keys = list(rows[0]) if rows else []
    means = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        means[key] = float(np.mean(values)) if values else None
    return means


def objective_deltas(input_dir: Path, candidate_dir: Path, release: str) -> dict[str, Any]:
    """Measure per-track degraded-input/restored-output objective metric deltas."""
    inputs = arena.index_side(input_dir, 'orig', release)
    outputs = arena.index_side(candidate_dir, 'candidate', release)
    if set(inputs) != set(outputs):
        missing = sorted(set(inputs) ^ set(outputs))
        raise ValueError(f'{candidate_dir}: candidate track set differs from input at {missing}')
    rows = []
    for number in sorted(inputs):
        before = cloud_metrics.measure_audio_file(inputs[number])
        after = cloud_metrics.measure_audio_file(outputs[number])
        rows.append({'track': number, 'input': inputs[number].name, 'output': outputs[number].name,
                     'delta': cloud_metrics.compare_metrics(before, after)})
    return {'tracks': rows, 'objective_delta_mean': _mean_numeric([row['delta'] for row in rows])}


def _candidate_audio_dir(run: Path, name: str) -> Path:
    return run / name / 'restored' if name == 'ours_tuned_v3' else run / name


def _run_gpu_candidate(name: str, input_dir: Path, out_dir: Path, *, runner, colab_auth: str,
                       colab_gpu: str, min_cu: float | None, declip_before_stems: bool) -> dict[str, Any]:
    model, task = GPU_CANDIDATES[name]
    cu_before = colab_runner.query_compute_units(auth=colab_auth, runner=runner)
    started = time.monotonic()
    result = colab_runner.run_colab_job(colab_runner.ColabJobConfig(
        input_path=input_dir, out_dir=out_dir, task=task, timeout_s=6 * 3600,
        gpu=colab_gpu, auth=colab_auth, min_cu=min_cu,
        extra_options={'declip_before_stems': True} if declip_before_stems else {},
    ), runner=runner)
    runtime = time.monotonic() - started
    cu_after = colab_runner.query_compute_units(auth=colab_auth, runner=runner)
    return {'model': model, 'runtime_s': round(runtime, 3), 'cu_before': cu_before,
            'cu_after': cu_after, 'cu_delta': round(cu_before - cu_after, 4),
            'colab_session': getattr(getattr(result, 'plan', None), 'session', None)}


def render_benchmark_report(summary: dict[str, Any]) -> str:
    lines = [f"# Benchmark: {summary['pack']}", '',
             f"Source: {summary['source']['type']} `{summary['source']['location']}`", '',
             '| candidate | runtime s | CU delta | DR delta | crest delta | LUFS delta | TP delta |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, row in summary['candidates'].items():
        delta = row['objective_delta_mean']

        def cell(key):
            value = delta.get(key)
            return '—' if value is None else f'{value:.2f}'

        lines.append(f"| {name} | {row['runtime_s']:.3f} | {row['cu_delta']:.4f} | "
                     f"{cell('dr_delta')} | {cell('crest_db_delta')} | {cell('lufs_i_delta')} | "
                     f"{cell('tp_dbfs_delta')} |")
    lines += ['', 'CU delta is the account balance decrease measured immediately around each '
              'GPU separator job; CPU candidates are exactly 0. Runtime is candidate generation '
              'wall time on this worker, not Arena measurement time.', '',
              '- [Machine summary](benchmark_summary.json)',
              '- [Multi-Master Arena](arena/REPORT.md) · [measurements](arena/summary.json)',
              '- [Blind ABX](abx/pack.json): share only `abx/`; the answer key is private.',
              '']
    return '\n'.join(lines)


def _execute_benchmark(run: Path, pack: str, candidates: list[str], scratch: Path, *,
                       runner, colab_auth: str, colab_gpu: str, min_cu: float | None,
                       declip_before_stems: bool, workers: int, tune_rounds: int) -> dict[str, Any]:
    input_dir = run / BENCH_INPUT
    rows = {}
    audio_dirs = {}
    cascade_src = None
    if any(name in CPU_CANDIDATES for name in candidates):
        cascade_src = pipeline.cascade_input(input_dir, scratch / 'flac')

    if 'ours_cpu_v3' in candidates:
        started = time.monotonic()
        restore_safe.restore_album(cascade_src, input_dir.parent / 'ours_cpu_v3',
                                   cascade_v3=True, workers=workers)
        rows['ours_cpu_v3'] = {'runtime_s': round(time.monotonic() - started, 3), 'cu_delta': 0.}
        audio_dirs['ours_cpu_v3'] = run / 'ours_cpu_v3'

    if 'ours_tuned_v3' in candidates:
        started = time.monotonic()
        tuning, recipe_path = agent_tune.tune_album(cascade_src, run / 'ours_tuned_v3',
                                                    rounds=tune_rounds, workers=2)
        if recipe_path != run / 'ours_tuned_v3/best_recipe.json' or not recipe_path.is_file():
            raise ValueError(f'tuning did not deliver its best recipe: {recipe_path}')
        rows['ours_tuned_v3'] = {'runtime_s': round(time.monotonic() - started, 3), 'cu_delta': 0.,
                                 'tuning_rounds': tuning.get('rounds', [])}
        audio_dirs['ours_tuned_v3'] = run / 'ours_tuned_v3/restored'

    for name in (n for n in candidates if n in GPU_CANDIDATES):
        rows[name] = _run_gpu_candidate(
            name, input_dir, run / name, runner=runner, colab_auth=colab_auth,
            colab_gpu=colab_gpu, min_cu=min_cu, declip_before_stems=declip_before_stems)
        audio_dirs[name] = run / name

    for name in candidates:
        rows[name].update(objective_deltas(input_dir, audio_dirs[name], pack))
    return {'candidates': rows, 'audio_dirs': audio_dirs}


def run_benchmark(*, gdrive_bench=None, local_bench=None, pack_name=None, candidates=None,
                  work_dir=None, remote_base=None, dry_run=True, runner=subprocess.run,
                  colab_auth='auto', colab_gpu=colab_runner.DEFAULT_GPU, min_cu=None,
                  declip_before_stems=False, workers=8, tune_rounds=3,
                  rclone_bin=None) -> dict[str, Any]:
    """Plan or execute one benchmark run; live Colab/Drive use requires dry_run=False."""
    if (gdrive_bench is None) == (local_bench is None):
        raise ValueError('choose exactly one of gdrive_bench or local_bench')
    if gdrive_bench and pack_name:
        raise ValueError('pack_name override is only valid for a local benchmark corpus')
    selected = parse_candidates(candidates)
    if workers < 1 or not 0 <= tune_rounds <= 12:
        raise ValueError('expected workers >= 1 and tune_rounds in [0, 12]')
    if (min_cu is not None or declip_before_stems) and not any(n in GPU_CANDIDATES for n in selected):
        raise ValueError('min_cu and declip_before_stems require a GPU benchmark candidate')
    pack = _pack_name(gdrive_bench, local_bench, pack_name)
    run = _run_dir(work_dir, pack)
    remote_uri = drive.build_remote_uri('runs/' + run.name, remote_base)
    source = ({'type': 'gdrive', 'location': drive.build_remote_uri(f'benchmarks/{pack}', remote_base)}
              if gdrive_bench else
              {'type': 'local', 'location': str(Path(local_bench).expanduser().resolve())})
    layout = validate_benchmark_tree(local_bench) if local_bench else None

    if dry_run:
        return {'schema_version': 1, 'dry_run': True, 'executed': False, 'pack': pack,
                'source': source, 'run_dir': str(run), 'remote_uri': remote_uri,
                'candidates': selected,
                'steps': ['stage benchmark input', 'generate selected candidates',
                          'measure objective deltas', 'run Multi-Master Arena',
                          'build blind ABX pack', 'write reports', 'push with rclone verification']}

    work = run.parent.parent
    work.mkdir(parents=True, exist_ok=True)
    run.parent.mkdir(parents=True, exist_ok=True)
    started_total = time.monotonic()
    with TemporaryDirectory(dir=work) as temp:
        scratch = Path(temp)
        if gdrive_bench:
            pulled = scratch / 'benchmark'
            drive.pull_benchmark(pack, pulled, remote_base=remote_base, dry_run=False,
                                 rclone_bin=rclone_bin, runner=runner)
            layout = validate_benchmark_tree(pulled)
        run.mkdir(parents=False, exist_ok=False)
        stage_benchmark_tree(layout, run)
        generated = _execute_benchmark(
            run, pack, selected, scratch, runner=runner, colab_auth=colab_auth,
            colab_gpu=colab_gpu, min_cu=min_cu, declip_before_stems=declip_before_stems,
            workers=workers, tune_rounds=tune_rounds)
        audio_dirs = generated['audio_dirs']

        masters = {}
        if (run / 'clean_ref').is_dir():
            masters['clean_ref'] = 'clean_ref'
        masters_root = run / 'masters'
        if masters_root.is_dir():
            for alias_dir in sorted(p for p in masters_root.iterdir() if p.is_dir()):
                masters[alias_dir.name] = f'masters/{alias_dir.name}'
        reference_names = list(masters)[:2]
        if not masters:
            masters['source_baseline'] = BENCH_INPUT
        manifest_candidates = {name: str(_candidate_audio_dir(run, name).relative_to(run))
                               for name in selected}
        release = {'release': pack, 'orig': BENCH_INPUT, 'masters': masters,
                   'candidates': manifest_candidates}
        write_json(run / 'manifest.json', {'releases': [release]})
        data = arena.run_measurement(run / 'manifest.json')
        if not data['track_rows']:
            raise ValueError('arena found no matched tracks')
        arena.write_arena(data, run / 'arena', run / 'arena/REPORT.md')

        entry = data['track_rows'][0]
        common = sorted(entry['tracks'])
        chosen = sorted({common[0], common[len(common) // 2], common[-1]})
        variants = {name: arena.index_side(run / masters[name], name, pack)
                    for name in reference_names}
        variants['orig'] = arena.index_side(run / BENCH_INPUT, 'orig', pack)
        for name in selected:
            variants[name] = arena.index_side(audio_dirs[name], name, pack)
        blind_pack(variants, chosen, run / 'abx', scratch)

        summary = {'schema_version': 1, 'dry_run': False, 'executed': True, 'pack': pack,
                   'source': source, 'run_dir': str(run), 'remote_uri': remote_uri,
                   'candidates': generated['candidates'],
                   'arena': {'manifest': 'manifest.json', 'summary': 'arena/summary.json',
                             'masters': list(masters), 'candidates': selected},
                   'abx': {'pack': 'abx/pack.json', 'answer_key': 'private/answer_key.json'},
                   'runtime_s': round(time.monotonic() - started_total, 3),
                   'upload': {'remote_uri': remote_uri, 'verification': 'rclone check --one-way'}}
        write_json(run / 'benchmark_summary.json', summary)
        report = render_benchmark_report(summary)
        (run / 'BENCHMARK_REPORT.md').write_text(report, encoding='utf-8')
        (run / 'REPORT.md').write_text(report, encoding='utf-8')
        transfer = drive.push_album(run, remote_base=remote_base, dry_run=False,
                                    rclone_bin=rclone_bin, runner=runner)
        summary['drive_transfer'] = transfer.to_dict() if hasattr(transfer, 'to_dict') else None
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--gdrive-bench', help='benchmark pack name under benchmarks/ on Drive')
    source.add_argument('--local-bench', type=Path, help='local benchmark corpus directory')
    parser.add_argument('--pack-name', help='single-component pack ID override for local corpora')
    parser.add_argument('--work-dir', type=Path, help='override MR_WORK_DIR')
    parser.add_argument('--candidates', nargs='+', metavar='NAME[,NAME]',
                        help=f'subset of {", ".join(CANDIDATES)} (default: all)')
    parser.add_argument('--execute', action='store_true',
                        help='actually spend Colab Compute Units and transfer Drive data')
    parser.add_argument('--remote-base', help='rclone remote base override')
    parser.add_argument('--rclone-bin', help='explicit rclone binary')
    parser.add_argument('--workers', type=int, default=8, help='CPU cascade full-track workers')
    parser.add_argument('--tune-rounds', type=int, default=3, help='tuning refinement rounds (0-12)')
    parser.add_argument('--colab-auth', choices=colab_runner.VALID_AUTHS, default='auto')
    parser.add_argument('--colab-gpu', choices=colab_runner.VALID_GPUS, default=colab_runner.DEFAULT_GPU)
    parser.add_argument('--min-cu', type=float, default=None,
                        help='required compute-unit balance before each GPU job')
    parser.add_argument('--declip-before-stems', action='store_true',
                        help='repair hard clipping on the mix before GPU stem separation')
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(gdrive_bench=args.gdrive_bench, local_bench=args.local_bench,
                               pack_name=args.pack_name, candidates=args.candidates,
                               work_dir=args.work_dir, remote_base=args.remote_base,
                               dry_run=not args.execute, colab_auth=args.colab_auth,
                               colab_gpu=args.colab_gpu, min_cu=args.min_cu,
                               declip_before_stems=args.declip_before_stems, workers=args.workers,
                               tune_rounds=args.tune_rounds, rclone_bin=args.rclone_bin)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError, arena.EvalError) as exc:
        parser.exit(1, f'colab_benchmark: {exc}\n')
    if result['dry_run']:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"Verified {result['run_dir']} -> {result['remote_uri']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
