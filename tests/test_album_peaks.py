"""Near-ceiling cases that a single oversampling grid can miss."""
import json
from dataclasses import replace

import numpy as np
import pytest

from rnext.album import peaks, preflight
from rnext.album.pipeline import Request, process
from rnext.album.store import State
from rnext.cloud.colab_worker import write_flac24
from rnext.dsp.contour import true_peak_dbfs


def _off_grid(rate):
    i = np.arange(rate // 2)
    x = (np.sin(np.pi * .5 * (i + .37)) * np.hanning(len(i)))[:, None]
    return x * 10**((-1.06 - true_peak_dbfs(x, rate)) / 20)


@pytest.mark.parametrize("rate", [22050, 44100, 48000, 96000])
def test_tone_passes_one_grid_but_exceeds_the_ceiling(rate):
    x = _off_grid(rate)
    readings = peaks.measure(x, rate, true_peak_dbfs(x, rate))
    assert readings["polyphase4_dbtp"] == pytest.approx(-1.06)
    assert readings["kaiser8_dbtp"] > -.95
    midpoint = len(x) // 2
    assert peaks.edge_peak(x[midpoint-256:midpoint], x[midpoint:midpoint+256]) > -.95


def test_partial_final_block_and_silent_channel():
    x = np.zeros((44100+111, 2), dtype="f")
    x[-5, 1] = .98
    present = peaks.measure(x, 44100, true_peak_dbfs(x, 44100))
    # All three meters must veto the tail even though 192 kHz does not
    # necessarily land exactly on a 44.1 kHz sample.
    assert min(present.values()) > -1
    assert present["kaiser8_dbtp"] == pytest.approx(20*np.log10(.98), abs=.001)
    assert max(peaks.measure(x[:128], 44100, -240).values()) <= -200


def test_never_treat_invalid_meter_output_as_silence():
    for raw in (b"", b"pk=nan", b"pk=-inf", b"pk=not-a-number", b"pk=-1"):
        with pytest.raises(ValueError):
            peaks._maximum(raw, b"pk=")


def test_doctor_exercises_the_real_filters_and_rejects_miscalibration(monkeypatch):
    assert preflight._meters() == peaks.POLICY
    monkeypatch.setattr(peaks, "measure", lambda *args, **kw: {"incorrect": -50.})
    report = preflight.doctor(offline=True)
    assert not report["ready"]
    assert any(r["name"] == "peak meters" and r["status"] == "error" for r in report["checks"])


def test_conflict_rejected_or_resolved_by_one_authorized_gain(tmp_path):
    src, dest = tmp_path / "source", tmp_path / "published"
    src.mkdir()
    for i, weight in enumerate((1., .4), 1):
        write_flac24(src / f"{i}.flac", weight * _off_grid(44100), 44100)
    req = Request("Off grid", str(dest), sources=(str(src),), offline=True, drive=False)
    with State(tmp_path / "private") as state:
        with pytest.raises(ValueError, match="allow-clean-trim"):
            process(state, req)
        assert not dest.exists()
        result = process(state, replace(req, allow_clean_trim=True))
    assert result["processed"] == 0
    assert -.25 < result["album_gain_db"] < -.1
    assert result["max_tp_dbtp"] <= -1
    report = json.loads((dest / "report.json").read_text())
    for track in report["tracks"]:
        assert max(track["qc"]["peak_meters"].values()) == track["qc"]["tp_dbtp"] <= -1
    html = (dest / "report.html").read_text()
    assert "4× true peak" in html and "8× delivery" in html and "R128 delivery upper bound" in html
