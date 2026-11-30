#!/usr/bin/env python3
"""Thin CLI for running heavy audio restoration tasks on Colab Pro+ GPUs.

Usage:
  python3 scripts/colab_restore.py --input track.wav --out-dir ./out --task gpu_smoke --gpu T4 --dry-run
  python3 scripts/colab_restore.py --input track.wav --out-dir ./out --task neural_declip --gpu L4 --drive-subpath smoke/run1
  python3 scripts/colab_restore.py --check-sessions
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rnext.cloud.colab_runner import (
    DEFAULT_AUTH,
    DEFAULT_GPU,
    VALID_AUTHS,
    VALID_GPUS,
    SUPPORTED_AUDIO_EXT,
    VALID_TASKS,
    ColabError,
    ColabJobConfig,
    check_active_sessions,
    run_colab_job,
)
from rnext.cloud.colab_worker import STEM_TASKS
from rnext.cloud.drive import DriveError
from rnext.cloud.metrics import MetricsError


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="colab_restore.py",
        description="Run GPU audio restoration on Google Colab with guaranteed auto-stop and SHA-256 manifests.",
    )
    p.add_argument("--input", type=Path, help="Local input audio file, or a flat album directory for album-capable tasks.")
    p.add_argument("--out-dir", type=Path, help="Local output directory for restored audio and manifest.json.")
    p.add_argument("--task", choices=VALID_TASKS, default="gpu_smoke", help="Restoration task (default: gpu_smoke).")
    p.add_argument("--colab-gpu", "--gpu", dest="gpu", choices=VALID_GPUS, default=DEFAULT_GPU,
                   help=f"Colab GPU tier (default: {DEFAULT_GPU}).")
    p.add_argument("--colab-auth", "--auth", dest="auth", choices=VALID_AUTHS, default=DEFAULT_AUTH,
                   help=f"Colab CLI auth strategy; 'auto' uses MR_COLAB_AUTH, then the oauth2 token "
                        f"cache, then adc (default: {DEFAULT_AUTH}).")
    p.add_argument("--session", default=None, help="Optional Colab session name.")
    p.add_argument("--timeout", type=float, default=600.0, help="Inactivity timeout in seconds (default: 600).")
    p.add_argument("--high-mem", action="store_true", help="Request high-RAM Colab machine.")
    p.add_argument("--keep-session", action="store_true", help="Keep Colab VM running after completion (default: auto-stop).")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs and print planned commands without starting a VM.")
    p.add_argument("--drive-subpath", default=None, help="Optional Google Drive subpath under remote base for post-run upload + check.")
    p.add_argument("--drive-remote", default=None, help="Override rclone remote base (default: MR_RCLONE_REMOTE or gdrive:darkfactory-storage/music-restoration).")
    p.add_argument("--colab-bin", default=None, help="Optional path to colab CLI executable.")
    p.add_argument("--rclone-bin", default=None, help="Optional path to rclone executable.")
    p.add_argument("--min-cu", type=float, default=None,
                   help="Fail before VM allocation unless the compute-unit balance is at least this value.")
    p.add_argument("--declip-before-stems", action="store_true",
                   help="Repair hard clipping on the mix before stem separation (stem tasks only).")
    p.add_argument("--iterations", type=int, default=None,
                   help="Neural declip iterations, 1..64 (neural_declip only).")
    p.add_argument("--clip-threshold", type=float, default=None,
                   help="Neural clipping threshold in [.90, .999] (neural_declip only).")
    p.add_argument("--n-fft", type=int, choices=(1024, 2048, 4096), default=None,
                   help="Neural declip FFT size (neural_declip only).")
    p.add_argument("--emit-arena-manifest", action="store_true",
                   help="Append a validated numbered orig/source_baseline/candidate Arena release to manifest.json.")
    p.add_argument("--check-sessions", action="store_true", help="Check active Colab sessions and exit (0 if 0 active, 1 otherwise).")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return p


def _arena_release(input_path: Path, out_dir: Path, task: str) -> dict:
    """Build and prevalidate the opt-in Arena release before any VM allocation."""
    from scripts import eval_vs_masters as arena

    source = input_path.expanduser().resolve()
    if not source.is_file() and not source.is_dir():
        raise ValueError(f'--emit-arena-manifest input is not a file or directory: {source}')
    candidate = out_dir.expanduser().resolve()
    root = source if source.is_dir() else source.parent
    if root == candidate or root in candidate.parents or candidate in root.parents:
        raise ValueError('--emit-arena-manifest requires disjoint source and candidate directories')
    release = source.name if source.is_dir() else source.stem
    try:
        orig_index = arena.index_side(root, 'orig', release)
    except arena.EvalError as exc:
        raise ValueError(f'malformed --emit-arena-manifest input: {exc}') from exc

    if source.is_dir():
        selected = {p for p in root.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXT}
        if not selected:
            raise ValueError('--emit-arena-manifest found no selected audio tracks')
        if set(orig_index.values()) != selected:
            raise ValueError('album orig side is not exactly the flat numbered worker input set')
    elif orig_index.get(arena.track_number(source.stem)) != source:
        raise ValueError(f'selected track is not a unique numbered orig track: {source.name}')

    if candidate.exists() and any(p.is_file() and p.suffix.lower() in arena.audio_measure.AUDIO_EXT
                                  for p in candidate.rglob('*')):
        raise ValueError('candidate directory already contains audio that would poison the Arena index')

    relative_orig = os.path.relpath(root, candidate)
    return {'release': release,
            'orig': relative_orig,
            'masters': {'source_baseline': relative_orig},
            'candidates': {f'ours_gpu_{task}': '.'}}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.check_sessions:
            no_active, text = check_active_sessions(auth=args.auth, colab_bin=args.colab_bin)
            if args.json:
                print(json.dumps({"no_active_sessions": no_active, "output": text}, indent=2))
            else:
                print(text or ("No active sessions." if no_active else "Active sessions detected."))
            return 0 if no_active else 1

        if not args.input or not args.out_dir:
            parser.error("--input and --out-dir are required unless --check-sessions is set")
        if args.declip_before_stems and args.task not in STEM_TASKS:
            parser.error("--declip-before-stems requires a stem task (demucs or bs_roformer)")
        extra_options = {key: getattr(args, key) for key in ('iterations', 'clip_threshold', 'n_fft')
                         if getattr(args, key) is not None}
        if extra_options and args.task != 'neural_declip':
            parser.error('neural declip controls require --task neural_declip')
        if args.declip_before_stems:
            extra_options['declip_before_stems'] = True
        arena_release = _arena_release(args.input, args.out_dir, args.task) if args.emit_arena_manifest else None

        cfg = ColabJobConfig(
            input_path=args.input,
            out_dir=args.out_dir,
            task=args.task,
            gpu=args.gpu,
            auth=args.auth,
            session=args.session,
            timeout_s=args.timeout,
            high_mem=args.high_mem,
            keep_session=args.keep_session,
            dry_run=args.dry_run,
            drive_subpath=args.drive_subpath,
            drive_remote_base=args.drive_remote,
            colab_bin=args.colab_bin,
            rclone_bin=args.rclone_bin,
            extra_options=extra_options,
            min_cu=args.min_cu,
            arena_release=arena_release,
        )
        res = run_colab_job(cfg)
    except (ColabError, DriveError, MetricsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json or args.dry_run:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"task={res.plan.task} gpu={res.plan.gpu} session={res.plan.session} sessions_clean={res.sessions_clean_after}")
        if res.output_audio_path:
            print(f"output: {res.output_audio_path}")
        if res.manifest_path:
            print(f"manifest: {res.manifest_path}")
        if res.drive_transfers:
            print(f"drive: uploaded {len(res.drive_transfers)} verified artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
