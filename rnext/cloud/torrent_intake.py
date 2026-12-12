"""Stage a worker-local album or a BitTorrent download without RPC or laptop state."""
from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from rnext.cloud.drive import album_name, assert_safe_local_path


class IntakeError(ValueError):
    """Invalid album layout or incomplete download."""


def _transmission(binary, source, dest, timeout, *, resume=False):
    # transmission-cli normally seeds indefinitely. A private completion hook
    # signals *this* parent to stop *this* child; no daemon, killall or RPC.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        done, hook = Path(tmp) / 'complete', Path(tmp) / 'on-done'
        hook.write_text(f'#!/bin/sh\n: > {shlex.quote(str(done))}\n')
        hook.chmod(0o700)
        cmd = [binary, '-g', tmp, '-w', str(dest), '-f', str(hook), source]
        if resume:
            cmd.insert(1, '--verify')
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as proc:
            deadline = time.monotonic() + timeout
            try:
                while not done.exists():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise IntakeError('transmission-cli timed out')
                    try:
                        code = proc.wait(timeout=min(1, remaining))
                    except subprocess.TimeoutExpired:
                        continue
                    if code or not done.exists():
                        raise IntakeError(f'transmission-cli exited before completion (exit {code})')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def download_torrent(source: str, dest: Path, *, client: str | None = None,
                     timeout: int = 6 * 3600, runner=subprocess.run, resume: bool = False) -> None:
    """Fetch into an empty directory or reverify pieces in private, pinned album scratch."""
    source = str(source)
    if source.startswith('magnet:'):
        uri = urlsplit(source)
        topics = parse_qs(uri.query).get('xt', [])
        if not any(re.fullmatch(r'urn:(?:btih:(?:[0-9a-f]{40}|[a-z2-7]{32})|btmh:1220[0-9a-f]{64})',
                                t, re.IGNORECASE) for t in topics):
            raise IntakeError('magnet requires a BitTorrent exact topic (xt)')
    else:
        path = Path(source).expanduser().resolve()
        if path.suffix.lower() != '.torrent' or not path.is_file():
            raise IntakeError(f'expected an existing .torrent file: {path}')
        source = str(path)
    if timeout <= 0 or client not in (None, 'aria2c', 'transmission-cli'):
        raise IntakeError('expected a positive timeout and aria2c or transmission-cli')
    binary = next((path for name in ([client] if client else ['aria2c', 'transmission-cli'])
                   if (path := shutil.which(name))), None)
    if not binary:
        raise IntakeError('install aria2c or transmission-cli on the worker')
    if resume and Path(dest).is_symlink():
        raise IntakeError('refusing linked staging directory')
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if not resume and any(dest.iterdir()):
        raise IntakeError(f'download directory must be empty: {dest}')
    if resume and any(p.is_symlink() for p in dest.rglob('*')):
        raise IntakeError('refusing linked staging entries')
    if Path(binary).name == 'transmission-cli':
        _transmission(binary, source, dest, timeout, resume=resume)
    else:
        cmd = [binary, '--no-conf=true', '--seed-time=0', '--allow-overwrite=false',
               '--dir', str(dest), '--', source]
        if resume:
            cmd[1:1] = ['--check-integrity=true', '--bt-hash-check-seed=false', '--auto-file-renaming=false']
        try:
            proc = runner(cmd, timeout=timeout, stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise IntakeError('aria2c timed out') from None  # do not log tracker URLs
        if proc.returncode:
            raise IntakeError(f'aria2c download failed (exit {proc.returncode})')


def stage_folder(source: Path, dest: Path) -> None:
    """Copy only lossless tracks from a flat album or orig/ + masters/<alias>/ layout.

    Torrent clients commonly create an extra enclosing release directory. Peel
    unambiguous wrappers, but never guess which of several albums to process.
    No ancillary files (torrent metadata, credentials, etc.) are published.
    """
    root = Path(source).expanduser().resolve()
    dest = Path(dest).resolve()
    if not root.is_dir() or dest.is_relative_to(root) or root.is_relative_to(dest):
        raise IntakeError('source must be a directory separate from the run directory')
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise IntakeError(f'run directory must be empty: {dest}')
    # Reject links before discovery/copy, including links to directories.
    if any(p.is_symlink() for p in root.rglob('*')):
        raise IntakeError(f'symlink in album: {root}')
    audio = {'.flac', '.wav'}
    while not (root / 'orig').exists() and not (root / 'masters').exists():
        children = list(root.iterdir())
        dirs = [p for p in children if p.is_dir()]
        if any(p.suffix.lower() in audio for p in children) or len(dirs) != 1:
            break
        root = dirs[0]
    orig = root / 'orig' if (root / 'orig').exists() else root
    sides = [(orig, Path('orig'))]
    masters = root / 'masters'
    if masters.exists():
        if not masters.is_dir():
            raise IntakeError('masters must be a directory of named editions')
        for side in sorted(p for p in masters.iterdir() if p.is_dir()):
            sides.append((side, Path('masters') / album_name(side.name)))
    plan = {}
    for side, relative in sides:
        if not side.is_dir():
            raise IntakeError(f'not an album directory: {side}')
        tracks = [p for p in side.iterdir() if p.suffix.lower() in audio and p.is_file()]
        if not tracks:
            raise IntakeError(f'no FLAC or WAV tracks in {side}')
        for track in tracks:
            assert_safe_local_path(track)
            plan[track] = dest / relative / track.name
    # Never silently omit a disc or treat a master as an original.
    if set(plan) != {p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in audio}:
        raise IntakeError('ambiguous album layout; use orig/ and masters/<alias>/ with flat tracks')
    for src, dst in plan.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def intake_album(source: str, dest: Path, *, kind: str, downloader=None) -> None:
    """Normalize local, torrent or magnet input to dest/orig and optional dest/masters."""
    if kind == 'local':
        stage_folder(Path(source), dest)
        return
    if kind not in ('torrent', 'magnet') or (kind == 'magnet') != str(source).startswith('magnet:'):
        raise IntakeError('expected a local folder, .torrent file or magnet URI of the selected kind')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        (downloader or download_torrent)(source, Path(tmp))
        stage_folder(Path(tmp), dest)
