"""Cloud workspace and album runner contracts; no audio tools or media required."""
import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rnext import features, workspace
from rnext.dsp import repair
from scripts import restore_safe as runner


def test_cloud_workspace_without_config(tmp_path, monkeypatch):
    root = tmp_path / "new" / "cloud"
    monkeypatch.setattr(workspace, "repo_root", lambda: tmp_path)
    monkeypatch.setenv("RESTORE_DATA_ROOT", str(tmp_path / "legacy"))
    monkeypatch.setenv("MR_WORK_DIR", str(root))
    cfg = workspace.load_config()
    assert root.is_dir() and cfg["data_root"] == str(root)
    assert cfg["budget_bytes"] == 40 * 1024**3
    assert cfg["dirs"] == {k: k for k in ("inbox", "work", "restored", "masters", "reports")}
    assert workspace.dir_of("masters") == root / "masters"


def test_cloud_workspace_overrides_configured_root(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/workspace.json").write_text(json.dumps({
        "data_root": "from-config", "budget_bytes": 12345, "dirs": {"work": "jobs"},
    }))
    monkeypatch.setattr(workspace, "repo_root", lambda: tmp_path)
    monkeypatch.setenv("RESTORE_DATA_ROOT", "from-legacy-env")
    monkeypatch.setenv("MR_WORK_DIR", str(tmp_path / "cloud"))
    assert workspace.dir_of("work") == tmp_path / "cloud/jobs"
    assert workspace.budget_bytes() == 12345


@pytest.mark.parametrize("helper", [features.decode_s16, features.decode_f32, features.lufs])
def test_ffmpeg_never_reads_stdin(monkeypatch, helper):
    commands = []

    def fake_run(cmd, **options):
        commands.append(cmd)
        return SimpleNamespace(stdout=bytes(8), stderr="" if options.get("text") else b"")

    monkeypatch.setattr(features, "ffprobe_audio", lambda path: {"sr": 44100})
    monkeypatch.setattr(features.subprocess, "run", fake_run)
    helper("track.flac")
    assert [cmd[:2] for cmd in commands] == [["ffmpeg", "-nostdin"]]


def test_engine_defaults():
    for entry in (repair.repair_audio, repair.select_restoration, repair.propose_declip_candidate,
                  runner.restore_track, runner.restore_album):
        assert inspect.signature(entry).parameters["declip_engine"].default == "aspade_v2"
    assert "current_snapshot" in repair.DECLIP_ENGINES


@pytest.mark.parametrize("options,chosen", [({}, "aspade_mit__v2_windowed"),
                                           ({"declip_engine": "current_snapshot"}, "consistent_sparse_declip")])
def test_track_uses_requested_engine(monkeypatch, options, chosen):
    x = np.zeros((1024, 1), dtype=np.float32)
    monkeypatch.setattr(runner, "_read_source", lambda src: ({"bps": 24}, "hash", x, 44100))
    monkeypatch.setattr(runner, "_deliver_track", lambda *args, **kw: args[7])
    report = runner.restore_track("source", "dest", mode="declip", **options)
    assert report["chosen"] == chosen


@pytest.mark.parametrize("flags,engine", [([], "aspade_v2"),
                                         (["--declip-engine", "current_snapshot"], "current_snapshot")])
def test_cli_passes_workers_and_engine(monkeypatch, flags, engine):
    calls = []
    monkeypatch.setattr(runner, "restore_album", lambda *a, **kw: calls.append(kw) or [])
    monkeypatch.setattr(sys, "argv", ["restore_safe", "--src", "in", "--out", "out",
                                      "--workers", "3", *flags])
    assert runner.main() == 0
    assert calls[0]["workers"] == 3 and calls[0]["declip_engine"] == engine


def _fake_album_track(source, **options):
    # Top-level so even a spawn-based process pool can pickle this job.
    return {"source": source.name, "status": "kept_original", "pid": os.getpid()}


@pytest.mark.parametrize("workers", [1, 2])
def test_album_order_in_memory_and_on_disk(tmp_path, monkeypatch, workers):
    names = ["03.flac", "01.flac", "02.flac"]
    for name in names:
        (tmp_path / name).touch()
    monkeypatch.setattr(runner, "_restore_album_track", _fake_album_track)
    monkeypatch.setattr(features, "decode_f32", lambda *a, **kw: (None, 44100))
    monkeypatch.setattr(runner, "measure", lambda *a: {"dr": 8})
    out = tmp_path / "output"
    rows = runner.restore_album(tmp_path, out, workers=workers)
    assert [row["source"] for row in rows] == sorted(names)
    assert json.loads((out / "report.json").read_text()) == rows
    assert all((row["pid"] == os.getpid()) == (workers == 1) for row in rows)


def test_freeze_locks_removed():
    for path in ("docs/validation/e4-freeze-manifest.json", "tests/test_e4_stereo_freeze.py",
                 "tests/test_e5_sealed_eval.py"):
        assert not (Path(__file__).resolve().parents[1] / path).exists()
