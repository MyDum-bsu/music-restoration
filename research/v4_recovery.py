"""Offline SIGKILL sweep across all six stages of a two-track CLI addition.

Each cut happens in a fresh child with a disposable, local-only job. Both
sides of every journal rename are exercised, plus the public directory rename.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.io import wavfile

from rnext.album.store import STAGES, State, inventory

ROOT = Path(__file__).resolve().parents[1]


def _child(base):
    """Inject faults only in this child. Never accept user commands or work directories."""
    from scripts.mr_cli.__main__ import main

    cuts = base / "cuts"
    rename, complete = Path.rename, State._complete

    def interrupt(key):
        # The external observer records each exact cut once, even after a
        # restart rolls an uncommitted transaction back.
        try:
            (cuts / key).touch(exist_ok=False)
        except FileExistsError:
            return
        os.kill(os.getpid(), signal.SIGKILL)

    def before(path, target):
        if path.suffix == ".part" and (path / "commit.json").is_file():
            interrupt("before-" + path.stem)
        if target == base / "delivery" and (cuts / "after-publication").exists():
            raise ValueError("duplicated local publication")
        result = rename(path, target)
        if target == base / "delivery":
            interrupt("after-publication")
        return result

    def after(state, key, signature, raw):
        interrupt("after-" + signature)
        complete(state, key, signature, raw)

    args = ["resume"] if any(cuts.iterdir()) else [
        "add-album", str(base / "Artist - Recovery"), "--offline", "--require-metadata",
        "--out", str(base / "delivery")]
    with patch.object(Path, "rename", before), patch.object(State, "_complete", after):
        return main([*args, "--work-dir", str(base / "state"), "--json"])


def _create(base):
    src = base / "Artist - Recovery"
    src.mkdir()
    (base / "cuts").mkdir()
    sr = 8000
    t = np.arange(4*sr)/sr
    music = .51*np.sin(2*np.pi*181*t) + .12*np.cos(2*np.pi*911*t)
    for num, x in enumerate((music[:2*sr].clip(-.41, .41), music[2*sr:]), 1):
        wavfile.write(src / f"{num:02d}.wav", sr, np.rint(x*32768).astype("<i2"))
        (src / f"{num:02d}.lrc").write_text("[00:00.00]Verse\n[00:01.00]Last line\n")
    Image.new("RGB", (1100, 1050), "teal").save(src / "cover.png")
    return src


def _sweep(base):
    code = ("from research.v4_recovery import _child, Path, sys\n"
            "raise SystemExit(_child(Path(sys.argv[1])))")
    counts = Counter()
    published = None
    for i in range(100):
        proc = subprocess.run([sys.executable, "-c", code, str(base)], cwd=ROOT,
                              timeout=120, text=True, capture_output=True)
        if proc.returncode == 0:
            return json.loads(proc.stdout), counts, published
        if proc.returncode != -signal.SIGKILL or len(list((base / "cuts").iterdir())) != i+1:
            raise RuntimeError(f"unexpected child exit {proc.returncode}: {proc.stdout} {proc.stderr}")
        with State(base / "state") as state:
            job, = state.jobs()
            if job["status"] != "interrupted" or not job["pending"] or any(job["exposure_micro"].values()):
                raise ValueError("restart did not identify the abandoned job")
            counts[job["pending"][-1]["stage"]] += 1
        if (base / "delivery").exists():
            files = inventory(base / "delivery")
            if published is not None and published != files:
                raise ValueError("published files changed during recovery")
            published = files
        print("Interrupted", i+1, job["pending"][-1]["stage"], job["pending"][-1]["unit"], flush=True)
    raise RuntimeError("recovery failed to converge")


def verify(base):
    src = _create(base)
    original = inventory(src)
    result, interrupted, published = _sweep(base)
    replay = subprocess.check_output(
        [sys.executable, "-m", "scripts.mr_cli", "resume", "--work-dir", str(base / "state"), "--json"],
        cwd=ROOT, timeout=120, text=True)
    if (json.loads(replay) != result or result["tracks"] != 2 or result["processed"] != 1
            or result["synced"] != 2 or not result["cover"] or result["new_edge_clicks"]
            or result["critic_status"] != {"offline_mock": 1, "no_candidate": 1}
            or result["max_tp_dbtp"] > -1. or inventory(src) != original
            or inventory(base / "delivery") != published):
        raise ValueError("release checks or replay identity failed")
    with State(base / "state") as state:
        job, = state.jobs()
        if (job["status"] != "done" or job["pending"] or state.db.execute(
                "PRAGMA integrity_check").fetchall() != [("ok",)] or
                state.db.execute("SELECT count(*) FROM ledger").fetchone()[0]):
            raise ValueError("incomplete or inconsistent journal")
        rows = state.db.execute("SELECT stage, unit, signature, attempts FROM steps").fetchall()
    expected = {"after-publication"} | {p + s for _, _, s, _ in rows for p in ("before-", "after-")}
    coverage = Counter(stage for stage, _, _, _ in rows for _cut in range(2))
    coverage[STAGES[-1]] += 1
    if (expected != {f.name for f in (base / "cuts").iterdir()} or set(interrupted) != set(STAGES)
            or interrupted != coverage):
        raise ValueError("incomplete interruption coverage")
    blocks = sum("-block-" in unit for _, unit, _, _ in rows)
    # The outer track waits for each nested solver commit twice. Publication
    # rechecks the existing tree once after the external rename.
    for stage, unit, _, attempts in rows:
        extra = 2*blocks if (stage, unit) == (STAGES[2], "001") else int((stage, unit) == (STAGES[-1], "local"))
        if attempts != 1+extra:
            raise ValueError(f"unexpected duplicate work at {stage}/{unit}: {attempts}")
    if not blocks:
        raise ValueError("fixture did not exercise nested solves")
    return {"listening": "offline_mock", "checkpoints": len(rows), "attempts": job["attempts"],
            "solver_blocks": blocks, "kills": len(expected), "kills_by_stage": dict(interrupted),
            "source_unchanged": True, "publication_unchanged": True, "replay_identical": True,
            "sqlite_integrity": "ok", "exposure_micro": job["exposure_micro"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.resolve()) as temp:
        record = verify(Path(temp))
    data = json.dumps(record, indent=2) + "\n"
    (out / "v4-recovery.json").write_text(data, encoding="utf-8")
    print(data)
