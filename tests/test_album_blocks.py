"""Power-loss recovery inside a single channel, before track selection."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import wavfile

from rnext.album.blocks import checkpoint_solver
from rnext.album.store import STAGES, State
from rnext.dsp import mastering

ROOT = Path(__file__).resolve().parents[1]


def test_block_replay_is_bit_exact_and_invalidates_only_damaged_work(tmp_path, monkeypatch):
    sr = 8000
    t = np.arange(32000)/sr
    w = .33*np.sin(2*np.pi*227*t) + .23*np.sin(2*np.pi*413*t)
    x = np.stack([w, -w], axis=1).astype("f")
    damaged = x.clip(-.37, .37)
    mask = x != damaged
    opts = {"iterations": 17, "block_seconds": .25}
    direct, meta = mastering.multiscale_declip(damaged, sr, mask, **opts)
    assert meta["solved_blocks"] > 2
    original = mastering.ReconstructionBlock.solve
    calls = []

    def count(self):
        calls.append((self.channel, self.start))
        return original(self)

    monkeypatch.setattr(mastering.ReconstructionBlock, "solve", count)
    with State(tmp_path) as state, state.run({"test": "blocks"}) as job:
        assert state.jobs()[0]["status"] == "running"
        opts["execute"] = checkpoint_solver(state, job, "001")
        for _ in range(2):
            actual, details = mastering.multiscale_declip(damaged, sr, mask, **opts)
            assert details == meta
            np.testing.assert_array_equal(direct, actual)
        assert len(calls) == len(set(calls)) == meta["solved_blocks"]
        outputs = list(tmp_path.rglob("values.npy"))
        assert len(outputs) == meta["solved_blocks"]
        outputs[0].write_bytes(b"torn block")
        repaired, _ = mastering.multiscale_declip(damaged, sr, mask, **opts)
        np.testing.assert_array_equal(direct, repaired)
        assert len(calls) == meta["solved_blocks"] + 1
        # A different compute budget must never receive the earlier values.
        opts["iterations"] += 1
        mastering.multiscale_declip(damaged, sr, mask, **opts)
        assert len(calls) == 2*meta["solved_blocks"] + 1


def test_process_death_mid_channel_keeps_completed_solve(tmp_path):
    rate = 8000
    src = tmp_path / "Artist - Long"
    src.mkdir()
    t = np.arange(rate*11)/rate
    audio = .51*np.sin(2*np.pi*181*t) + .12*np.cos(2*np.pi*911*t)
    wavfile.write(src / "01.wav", rate, np.rint(audio.clip(-.41, .41)*32768).astype("<i2"))
    state, dest = tmp_path / "state", tmp_path / "delivery"
    code = """
import os, sys
from rnext.album.store import State, STAGES
from scripts.mr_cli.__main__ import main
complete = State._complete
def cut_power(self, key, signature, raw):
    complete(self, key, signature, raw)
    if key[1:] == (STAGES[2], '001-block-0-0'):
        os._exit(88)
State._complete = cut_power
raise SystemExit(main(sys.argv[1:]))
"""
    result = subprocess.run([sys.executable, "-c", code, "add-album", str(src), "--offline",
                             "--work-dir", str(state), "--out", str(dest)],
                            cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 88 and not dest.exists(), result.stdout + result.stderr
    stopped, = json.loads(subprocess.check_output(
        [str(ROOT / "mr"), "status", "--work-dir", str(state), "--json"], cwd=ROOT))["jobs"]
    assert stopped["status"] == "interrupted" and stopped["exposure_micro"] == {"USD": 0, "CU": 0}
    assert stopped["pending"] == [{"stage": STAGES[2], "unit": "001", "attempts": 1,
                                    "status": "interrupted", "error": None}]
    assert stopped["checkpoints"] == stopped["attempts"] == stopped["complete"] + 1
    resume = [str(ROOT / "mr"), "resume", "--work-dir", str(state), "--json"]
    first = json.loads(subprocess.check_output(resume, cwd=ROOT))
    assert first["processed"] == 1 and first == json.loads(subprocess.check_output(resume, cwd=ROOT))
    with State(state) as saved:
        # Default requests keep the original v4 fingerprint and its ledger.
        assert "extended_declip" not in saved.config(first["job"])
        done, = saved.jobs()
        assert done["pending"] == [] and done["attempts"] == done["complete"] + 1
        rows = saved.db.execute("SELECT unit, attempts, status FROM steps WHERE stage=?",
                                (STAGES[2],)).fetchall()
        blocks = [r for r in rows if r[0].startswith("001-block-")]
        assert len(blocks) == 2 and all(r[1:] == (1, "done") for r in blocks)
        assert ("001", 2, "done") in rows
