"""Real FLAC round trips and abrupt process death through the six album stages."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import wave

from mutagen.flac import FLAC
from bs4 import BeautifulSoup
import numpy as np
from PIL import Image
import pytest
from scipy.io import wavfile

from research.corpus_synth import _clean_music_signal
from rnext.album import abx, preflight, quality
from rnext.album.critic import OfflineCritic
from rnext.album.pipeline import Request, process
from rnext.album.store import Artifact, LeaseBusy, STAGES, State, inventory
from rnext.cloud.colab_worker import write_flac24

ROOT = Path(__file__).resolve().parents[1]
RATE = 12000


def track(x, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_flac24(path, x, RATE)
    return path


def offline(src, dest, **kwargs):
    return Request(name="Tides - Aphelion", sources=(str(src),), dest=str(dest), offline=True,
                   drive=False, usd_micro=0, **kwargs)


def cli(*args, env=None):
    p = subprocess.run([str(ROOT / "mr"), *map(str, args), "--json"], cwd=ROOT,
                       text=True, capture_output=True, env=env)
    assert p.returncode == 0, p.stdout + p.stderr
    return json.loads(p.stdout)


def pcm(path):
    with wave.open(str(path), "rb") as wav:
        return wav.readframes(wav.getnframes())


def test_ten_clean_stereo_masters_retain_every_sample_after_delivery(tmp_path):
    """Exercise the entire path with native, percussive, quiet and inverted controls."""
    src, dest = tmp_path / "masters", tmp_path / "published"
    src.mkdir()
    expected = []
    for i in range(10):
        x = _clean_music_signal(3970+i, RATE, 1.25, percussive=i % 2 == 1, quiet_tail=i == 4)
        if i == 7:
            x[:, 1] = -x[:, 0]
        if i == 9:
            x[:, 1] = 0
        q = np.rint(x * (3000 + 1500*i)).astype("<i2")
        expected.append(q)
        wavfile.write(src / f"{i+1:02d} - Study {i+1}.wav", RATE, q)

    class NoRequests:
        def listen(self, *args):
            pytest.fail("clean audio sent to a critic")

    with State(tmp_path / "state") as state:
        result = process(state, offline(src, dest), critic=NoRequests())
    doc = json.loads((dest / "report.json").read_text())
    assert result["processed"] == 0 and result["critic_status"] == {"no_candidate": 10}
    assert result["max_tp_dbtp"] <= -1 and result["new_edge_clicks"] == 0
    assert result["album_gain_db"] == 0 and result["arc_drift_lu"] == 0
    assert len(doc["boundaries"]) == 9
    for path, original, row in zip(sorted(dest.glob("*.flac")), expected, doc["tracks"], strict=True):
        pcm_out, rate = quality.decode(path)
        assert row["diagnosis"]["evidence"] == "preserve" and row["qc"]["bit_exact_pcm"]
        assert rate == RATE and row["qc"]["max_error"] == 0
        np.testing.assert_array_equal(pcm_out, original / 32768.)


def test_periodic_ambiguous_peaks_never_reach_a_solver_or_critic(tmp_path, monkeypatch):
    src, dest = tmp_path / "in", tmp_path / "out"
    signal = np.cos(2*np.pi*(np.arange(RATE) + .5)/96)
    originals = [track((.55*signal)[:, None], src / "01.flac"),
                 track((.37*np.sign(signal))[:, None], src / "02.flac")]
    monkeypatch.setattr(quality, "propose", lambda *a, **kw: pytest.fail("unnecessary solve"))
    monkeypatch.setattr(OfflineCritic, "listen", lambda *a: pytest.fail("unnecessary review"))
    with State(tmp_path / "state") as state:
        result = process(state, offline(src, dest))
    assert result["processed"] == 0 and result["critic_status"] == {"no_candidate": 2}
    doc = json.loads((dest / "report.json").read_text())
    assert all(t["clip_density"] == 0 for t in doc["ranking"]["editions"][0]["tracks"])
    assert all(t["diagnosis"]["ambiguous_samples"] > 0 for t in doc["tracks"])
    for original, output in zip(originals, sorted(dest.glob("*.flac")), strict=True):
        np.testing.assert_array_equal(quality.decode(original)[0], quality.decode(output)[0])


def test_competing_jobs_stop_before_solve_and_publication_can_resume(tmp_path, monkeypatch):
    src, dest = tmp_path / "in", tmp_path / "out"
    track(_clean_music_signal(6225, RATE, 1.)*.5 + .03, src / "01.flac")
    request = offline(src, dest)
    competitor = replace(request, extended_declip=True)
    with State(tmp_path / "state") as state:
        def contend(stage, job):
            if stage == STAGES[0]:
                with pytest.raises(LeaseBusy):
                    process(state, competitor)

        result = process(state, request, progress=contend)
        assert result["processed"] == 1
        hashes = inventory(dest)
        monkeypatch.setattr(quality, "tune", lambda *a, **k: pytest.fail("duplicate restoration"))
        monkeypatch.setattr(quality, "listen", lambda *a: pytest.fail("duplicate listening request"))
        with pytest.raises(FileExistsError, match="refusing to overwrite"):
            process(state, competitor)
        assert process(state, request) == result and inventory(dest) == hashes
        (dest / "report.json").write_text("{}")
        with pytest.raises(FileExistsError, match="refusing to overwrite"):
            process(state, request)


def test_album_gapless_clip_dc_phase_lyrics_and_abx(tmp_path, monkeypatch):
    src, dest = tmp_path / "inbox", tmp_path / "out"
    clean = _clean_music_signal(9247, RATE, 9, percussive=True) * .74
    left, middle, right = np.split(clean, 3)
    left[:, 1] = -left[:, 0]
    tracks = [track(x, src / f"{i:02d} - Song {i}.flac") for i, x in
              enumerate((left, middle.clip(-.26, .26), right + .027), 1)]
    Image.new("RGB", (1200, 1100), "teal").save(src / "front.png")
    for path in tracks:
        path.with_suffix(".lrc").write_text("[00:00.00]First\n[00:01.00]Second\n")
    original = inventory(src)
    order = []
    request = offline(src, dest, require_metadata=True)
    with State(tmp_path / "state") as state:
        result = process(state, request, progress=lambda stage, _: order.append(stage))
        assert order == list(STAGES)
        assert result["tracks"] == 3 and result["processed"] == 2
        assert result["critic_status"] == {"offline_mock": 2, "no_candidate": 1}
        assert result["exposure_micro"] == {"USD": 0, "CU": 0} and result["new_edge_clicks"] == 0
        assert result["synced"] == 3 and result["spend_or_reserved_micro"] == {"USD": 0, "CU": 0}
        assert result["cover"]["width"] == 1200 and result["cover"]["height"] == 1100
        assert inventory(src) == original
        doc = json.loads((dest / "report.json").read_text())
        assert str(tmp_path) not in json.dumps(doc)
        assert doc["max_tp_dbtp"] <= -1.0 and doc["arc_drift_lu"] <= .5
        assert doc["album_gain_db"] == 0
        assert len(doc["boundaries"]) == 2 and doc["new_edge_clicks"] == 0
        for seam in doc["boundaries"]:
            assert seam["slope_error"] == seam["derivative_error"] == 0
        a, b, c = doc["tracks"]
        assert a["qc"]["bit_exact_pcm"] and a["qc"]["correlation"] == pytest.approx(-1.)
        assert b["diagnosis"]["masked_samples"] > 0 and b["proposal"]["repair"]["iterations"] > 0
        assert c["diagnosis"]["evidence"] == "dc_offset"
        assert all(t["qc"]["correlation"] >= t["diagnosis"]["correlation"]-.02 for t in doc["tracks"])
        for name in dest.glob("*.flac"):
            tagged = FLAC(name)
            assert tagged["album"] == ["Aphelion"] and tagged["artist"] == ["Tides"]
            assert tagged["syncedlyrics"][0] == name.with_suffix(".lrc").read_text().strip()
            assert tagged.pictures[0].height == 1100
        after, _ = quality.decode(next(dest.glob("003*.flac")))
        assert abs(after.mean()) < .005
        key = Path(result["abx_key"])
        assert not key.is_relative_to(dest)
        answers = json.loads(key.read_text())
        assert set(answers) == {"002", "003"}
        for number, labels in answers.items():
            pack = dest / "listening" / number
            assert pcm(pack / "X.wav") == pcm(pack / (labels["X"] + ".wav"))
            # A release manifest must not give away X via a repeated file checksum.
            assert len({(pack / f"{k}.wav").read_bytes() for k in "ABX"}) == 3
            assert Image.open(pack / "spectrum.png").width >= 1000
            assert "answer" not in inventory(pack)
        html = (dest / "report.html").read_text()
        assert result["blind_report"] == (dest / "report.html").as_uri() + "#blind"
        assert "Aphelion" in html and html.count("<audio") == 6
        assert "0 of 2" in html and "Compare source and delivery" in html
        assert "script-src 'sha256-" in html and "current.currentTime = at" in html
        assert all("dr" in t["qc"] and "crest_db" in t["qc"] for t in doc["tracks"])
        # Score a complete synthetic ballot. The report includes only a
        # randomized trial checksum and never needs the private key to play.
        soup = BeautifulSoup(html, "html.parser")
        boxes = soup.select(".ballot")
        assert [b["data-track"] for b in boxes] == ["002", "003"]
        assert soup.select_one("#save")["data-job"] == result["job"]
        assert "abx-key" not in html and "abx-key.json" not in inventory(dest)
        trials = []
        for box in boxes:
            number = box["data-track"]
            label = answers[number]
            other = {"A": "B", "B": "A"}
            trials.append({"track": number, "sample": box["data-sample"],
                           "match": label["X"] if number == "002" else other[label["X"]],
                           "prefer": other[label["source"]] if number == "002" else "none"})
        ballot = {"schema": "mr-abx/v1", "job": result["job"], "trials": trials}
        sheet = tmp_path / "ballot.json"
        sheet.write_text(json.dumps(ballot))
        assert cli("score-abx", sheet, "--work-dir", state.root) == {
            "job": result["job"], "trials": 2, "correct": 1,
            "preferences": {"source": 0, "delivery": 1, "no_preference": 1}}
        for invalid in (trials[:1], [*trials, trials[0]], [dict(trials[0], match="X"), trials[1]],
                        [dict(trials[0], sample=trials[1]["sample"]), trials[1]]):
            with pytest.raises(ValueError):
                abx.score(state, {**ballot, "trials": invalid})
        with pytest.raises(ValueError, match="invalid ABX"):
            abx.score(state, {**ballot, "job": "../outside"})
        saved = key.read_bytes()
        key.write_bytes(b"{}")
        with pytest.raises(ValueError, match="damaged private"):
            abx.score(state, ballot)
        key.write_bytes(saved)
        for line in (dest / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == digest

        # Restarts revalidate integrity without redoing successful stages.
        monkeypatch.setattr(quality, "decode", lambda *a: pytest.fail("duplicate decode"))
        assert process(state, request) == result
        assert state.db.execute("SELECT max(attempts) FROM steps").fetchone() == (1,)


def test_extended_schedule_is_opt_in_and_survives_cli_resume(tmp_path):
    signal = _clean_music_signal(9247, RATE, 3, percussive=True) * .74
    source = track(signal.clip(-.23, .23), tmp_path / "in/01.flac")
    dest, root = tmp_path / "out", tmp_path / "state"
    result = cli("add-album", "Tides - Aphelion", "--source", source, "--out", dest,
                 "--work-dir", root, "--offline", "--extended-declip")
    assert result["processed"] == 1 and result["exposure_micro"] == {"CU": 0, "USD": 0}
    assert cli("resume", result["job"], "--work-dir", root) == result
    report = json.loads((dest / "report.json").read_text())
    assert report["tracks"][0]["proposal"]["repair"]["iterations"] == 640
    with State(root) as state:
        assert state.config(result["job"])["extended_declip"] is True
        assert state.db.execute("SELECT max(attempts) FROM steps").fetchone() == (1,)


def test_metallic_veto_injected_after_actual_repair(tmp_path):
    x = _clean_music_signal(9247, RATE, 3, percussive=True) * .74
    source = track(x.clip(-.23, .23), tmp_path / "in" / "1.flac")
    request = offline(source, tmp_path / "out")
    with State(tmp_path / "state") as state:
        result = process(state, request, critic=OfflineCritic({"001": ["metallic_sheen"]}))
    assert result["vetoes"] == ["001"] and result["processed"] == 0
    row = json.loads((tmp_path / "out/report.json").read_text())["tracks"][0]
    assert row["critic"]["defects"] == ["metallic_sheen"]
    assert not row["listening"]["abx"] and row["qc"]["bit_exact_pcm"]
    np.testing.assert_array_equal(quality.decode(source)[0], quality.decode(next((tmp_path / "out").glob("*.flac")))[0])


def test_late_metallic_residue_is_present_in_the_vetoed_audio_only(tmp_path, monkeypatch):
    """Inject a known FM residue upstream of the DSP gates. Inspect the exported WAVs."""
    t = np.arange(20*RATE) / RATE
    source = track((.26*np.sin(2*np.pi*440*t) + .027)[:, None], tmp_path / "in/01.flac")
    request = offline(source, tmp_path / "out")
    propose = quality.propose

    def with_residue(*args, **kwargs):
        y, mask, info = propose(*args, **kwargs)
        # Simulate an objectionable narrow-band stem artifact on an otherwise
        # valid DC correction. The first 15 seconds contain no such residue.
        envelope = np.clip(np.minimum(t - 17, 19 - t)*50, 0., 1.)
        y[:, 0] += .015*envelope*np.sin(2*np.pi*4700*t + 14*np.sin(2*np.pi*2*t))
        return y, mask, info

    def residue_level(blob):
        rate, data = wavfile.read(io.BytesIO(blob))
        assert rate == RATE and len(data) == 15*RATE
        # This fixture has a known isolated band. A listener's ability to
        # identify an artifact in arbitrary music is a separate question.
        bins = np.fft.rfftfreq(len(data), 1/rate)
        spectrum = np.fft.rfft(data / 32768.) / len(data)
        return np.linalg.norm(spectrum[(bins > 4500) & (bins < 4900)])

    reviewed = []

    class ResidueProbe(OfflineCritic):
        def listen(self, track, pair):
            reviewed.append(track)
            # Include the complete full-strength interval between the two 20 ms ramps.
            assert pair.info["start_seconds"] + pair.info["seconds"] >= 18.98
            assert residue_level(pair.a) < .0001
            assert residue_level(pair.b) > .001
            return super().listen(track, pair)

    monkeypatch.setattr(quality, "propose", with_residue)
    critic = ResidueProbe({"001": ["metallic_sheen"]})
    with State(tmp_path / "state") as state:
        result = process(state, request, critic=critic)
        assert process(state, request, critic=critic) == result
        assert state.db.execute("SELECT count(*) FROM ledger").fetchone() == (0,)
    assert result["vetoes"] == reviewed == ["001"]
    assert result["processed"] == 0 and "blind_report" not in result
    out = tmp_path / "out"
    assert not list(out.rglob("*.wav"))
    np.testing.assert_array_equal(quality.decode(source)[0], quality.decode(next(out.glob("*.flac")))[0])


def test_provider_credit_failure_holds_publication_until_explicit_resume(tmp_path, monkeypatch, capsys):
    """Exercise the normal online control flow with isolated catalog and HTTP doubles."""
    from rnext.album import critic, metadata, pipeline

    src, dest = tmp_path / "in", tmp_path / "out"
    t = np.arange(2*RATE)[:, None] / RATE
    originals = [track(.25*np.sin(2*np.pi*f*t) + .045, src / f"{i}.flac")
                 for i, f in enumerate((344., 492.), 1)]
    key = tmp_path / "api.env"
    key.write_text("OPENAI_API_KEY=synthetic-key")
    calls = []

    class Refused:
        status_code = 429

        def json(self):
            return {"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted"}}

    def post(url, **kwargs):
        assert url == critic.RESPONSES and kwargs["json"]["model"] == critic.MODEL
        calls.append(url)
        if len(calls) == 1:
            return Refused()
        from types import SimpleNamespace
        answer = json.dumps({"verdict": "flag" if len(calls) == 2 else "unsure",
                             "defects": [], "evidence": "test"})
        return SimpleNamespace(status_code=200, json=lambda: {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}],
            "status": "completed", "model": critic.MODEL,
            "usage": {"input_tokens": 852, "output_tokens": 71}})

    from scripts.mr_cli.__main__ import main
    catalog = metadata.Catalog(offline=True)
    monkeypatch.setattr(metadata, "Catalog", lambda offline: catalog)
    monkeypatch.setattr(pipeline, "NativeCritic",
                        lambda *args, **kw: critic.NativeCritic(*args, key_path=key, post=post, **kw))
    options = ["--work-dir", str(tmp_path / "state"), "--json"]
    add = ["add-album", "Tides - Aphelion", "--source", str(src), "--out", str(dest),
           "--no-drive", *options]
    for _ in range(2):
        assert main(add) == 1
        assert "http_429" in json.loads(capsys.readouterr().out)["detail"]
        assert not dest.exists() and calls == [critic.RESPONSES]
    with State(tmp_path / "state") as state:
        job, = state.jobs()
        assert job["status"] == "interrupted" and job["pending"][0]["stage"] == pipeline.QA
        assert job["exposure_micro"]["USD"] == critic.RESERVE_USD_MICRO
    for _ in range(2):
        assert main(["resume", job["job"], *options]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["critic_status"] == {"native": 2}
        assert result["vetoes"] == ["001", "002"] and result["processed"] == 0
        assert result["exposure_micro"]["USD"] == 3 * critic.RESERVE_USD_MICRO
        assert calls == [critic.RESPONSES] * 3
    for original, delivered in zip(originals, sorted(dest.glob("*.flac")), strict=True):
        np.testing.assert_array_equal(quality.decode(original)[0], quality.decode(delivered)[0])


def test_required_sidecars_can_be_added_without_repeating_qa(tmp_path, monkeypatch):
    x = _clean_music_signal(9247, RATE, 3, percussive=True) * .74
    first = track(x, tmp_path / "in" / "01 - Intro.flac")
    first.with_suffix(".lrc").write_text("[00:00.00]Intro\n")
    source = track(x.clip(-.23, .23), tmp_path / "in" / "02 - Tide.flac")
    dest = tmp_path / "release"
    request = offline(source.parent, dest, require_metadata=True)
    with State(tmp_path / "state") as state:
        with pytest.raises(ValueError, match="verified artwork"):
            process(state, request)
        assert not dest.exists()
        previous = state.config()
        assert Request(**previous).require_metadata
        monkeypatch.setattr(quality, "listen", lambda *a: pytest.fail("duplicate listening request"))
        monkeypatch.setattr(quality, "tune", lambda *a, **kw: pytest.fail("duplicate restoration"))
        Image.new("RGB", (1000, 1000), "teal").save(source.parent / "front.png")
        with pytest.raises(ValueError, match="synced lyrics"):
            process(state, Request(**previous))
        assert not dest.exists()
        source.with_suffix(".lrc").write_text("[00:00.00]A line\n[00:01.00]A second line\n")
        result = process(state, Request(**previous))
        assert result["processed"] == 1 and result["synced"] == 2 and result["cover"]["width"] == 1000
        assert result["critic_status"] == {"offline_mock": 1, "no_candidate": 1}
        assert process(state, Request(**previous)) == result
        assert state.db.execute(
            "SELECT DISTINCT attempts FROM steps WHERE stage IN (?,?,?,?)", STAGES[:4]).fetchall() == [(1,)]
        attempts = dict(state.db.execute("SELECT unit, attempts FROM steps WHERE stage=?", (STAGES[4],)))
        assert attempts["release"] == 2 and attempts["001"] == 1 and attempts["002"] == 2


def test_clean_headroom_conflict_blocks_then_explicit_uniform_trim(tmp_path):
    t = np.arange(RATE) / RATE
    x = np.sin(2*np.pi*337*t)[:, None] * .97
    paths = [track(scale*x, tmp_path / "in" / f"{i}.flac") for i, scale in enumerate((1., .4))]
    request = offline(paths[0].parent, tmp_path / "out")
    with State(tmp_path / "state") as state:
        with pytest.raises(ValueError, match="allow-clean-trim"):
            process(state, request)
        assert not (tmp_path / "out").exists()
        result = process(state, replace(request, allow_clean_trim=True))
    assert result["max_tp_dbtp"] <= -1 and result["processed"] == 0
    doc = json.loads((tmp_path / "out/report.json").read_text())
    assert doc["album_gain_db"] < 0
    for source, output in zip(paths, sorted((tmp_path / "out").glob("*.flac")), strict=True):
        np.testing.assert_allclose(quality.decode(output)[0],
                                   quality.decode(source)[0] * 10**(doc["album_gain_db"]/20), atol=2e-7)


def test_late_veto_avoids_forcing_protected_audio_quieter(tmp_path, monkeypatch):
    x = np.zeros((2048, 1), dtype="f")
    x[512] = .33
    monkeypatch.setattr(quality, "decode", lambda path: (x, RATE))
    tracks = []
    for number, peak, accepted in (("001", .95, True), ("002", .82, False), ("003", .5, True)):
        output = tmp_path / number
        output.mkdir()
        y = x.copy()
        y[512] = peak
        np.save(output / "candidate.npy", y)
        profile = {"tp_dbfs": quality.true_peak_dbfs(x, RATE), "sample_rate": RATE, "channels": 1}
        tracks.append({"id": number, "source": number, "diagnosis": Artifact(output, profile, {}),
                       "qa": Artifact(output, {"accepted": accepted}, {}),
                       "proposal": Artifact(output, {"pre_gain_tp": quality.true_peak_dbfs(y, RATE)}, {})})
    plan = quality.plan_album(tracks)
    assert plan["gain_db"] == 0. and plan["reverted"] == ["001"] and plan["protected"] == ["001", "002"]
    authorized = quality.plan_album(tracks, allow_clean_trim=True)
    assert authorized["gain_db"] < 0. and authorized["protected"] == ["002"]


def test_real_exit_between_tag_rename_and_sqlite_commit_resume_latest(tmp_path):
    src, dest, state = tmp_path / "Tides - Aphelion", tmp_path / "release", tmp_path / "jobs"
    src.mkdir()
    wave_in = np.rint(_clean_music_signal(57, RATE, 2) * 16000).astype("i2")
    wavfile.write(src / "full.wav", RATE, wave_in)
    (src / "full.cue").write_text('FILE "full.wav" WAVE\n TRACK 01 AUDIO\n  TITLE "North"\n'
        '  INDEX 01 00:00:00\n TRACK 02 AUDIO\n  TITLE "South"\n  INDEX 00 00:00:65\n  INDEX 01 00:01:00\n')
    (src / "01 - North.lrc").write_text("[00:00.00]Northern song")
    (src / "02. South.LRC").write_text("[00:00.00]Southern song")
    (src / "02 - Other.lrc").write_text("[00:00.00]Wrong title")
    (src / "full.lrc").write_text("[00:00.00]Wrong image-wide lyrics")
    Image.new("RGB", (1100, 1100), "teal").save(src / "front.png")
    code = """
import os, sys
from rnext.album.store import State, STAGES
from scripts.mr_cli.__main__ import main
complete = State._complete
def crash(self, key, signature, raw):
    if key[1:] == (STAGES[4], '001'):
        os._exit(87)
    complete(self, key, signature, raw)
State._complete = crash
raise SystemExit(main(sys.argv[1:]))
"""
    args = ("add-album", str(src), "--work-dir", str(state), "--out", str(dest), "--offline",
            "--require-metadata")
    p = subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, text=True, capture_output=True)
    assert p.returncode == 87 and not dest.exists(), p.stdout + p.stderr
    result = cli("resume", "--work-dir", state)
    assert cli(*args) == result
    assert result["tracks"] == result["synced"] == 2 and result["processed"] == 0
    paths = sorted(dest.glob("*.flac"))
    assert [FLAC(p)["title"][0] for p in paths] == ["North", "South"]
    assert [FLAC(p)["syncedlyrics"][0] for p in paths] == [
        "[00:00.00]Northern song", "[00:00.00]Southern song"]
    np.testing.assert_array_equal(np.concatenate([quality.decode(p)[0] for p in paths]), wave_in / 32768.)
    job, = cli("status", "--work-dir", state)["jobs"]
    assert job["status"] == "done" and job["complete"] == job["checkpoints"]
    with State(state) as store:
        assert store.db.execute("SELECT DISTINCT attempts FROM steps").fetchall() == [(1,)]
        assert store.db.execute("SELECT count(*) FROM ledger").fetchone() == (0,)


def test_doctor_offline_and_unavailable_secrets(monkeypatch):
    for key in ("_key", "_account", "_phone", "_colab"):
        monkeypatch.setattr(preflight, key, lambda: pytest.fail("offline probe"))
    assert preflight.doctor(offline=True)["ready"]
    def missing():
        raise RuntimeError("PRIVATE string")
    for key in ("_key", "_account", "_phone", "_colab"):
        monkeypatch.setattr(preflight, key, missing)
    result = preflight.doctor()
    assert not result["ready"] and "PRIVATE" not in json.dumps(result)
    assert {c["name"] for c in result["checks"] if c["status"] == "error"} == {
        "rclone gdrive:", "openai-api.env"}


def test_no_network_offline_and_budget_limits(tmp_path):
    for settings in ({"tracker": True}, {"phone": ""}, {"cu_micro": 5000000},
                     {"usd_micro": 2000001}, {"usd_micro": -1}, {"cu_micro": 10000001}):
        with pytest.raises(ValueError):
            Request("Example", str(tmp_path), offline=True, **settings)
    with State(tmp_path / "state") as state:
        with pytest.raises(FileNotFoundError, match="absent"):
            process(state, Request("Absent", str(tmp_path / "out"), library=str(tmp_path / "empty"), offline=True))


def test_blank_cli_input_cannot_select_the_current_directory(tmp_path, monkeypatch):
    from scripts.mr_cli.__main__ import _parser, _request

    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="nonempty album"):
        _request(_parser().parse_args(["add-album", "  "]))


def test_seam_gate_catches_nearby_spike_even_when_endpoint_identical(monkeypatch):
    x = np.zeros((1000, 2), dtype="f")
    y = x.copy()
    y[2, 1] = .15
    tracks = [{"source": "a", "id": "1"}, {"source": "b", "id": "2"}]
    monkeypatch.setattr(quality, "decode", lambda path: (y if path == "bad" else x, RATE))
    with pytest.raises(ValueError, match="boundary"):
        quality.verify_boundaries(tracks, ["ok", "bad"], {"gain_db": 0})


def test_phase_inversion_and_stereo_collapse_rejected():
    x = _clean_music_signal(783, RATE, 2)
    x[:, 1] = .8 * x[:, 0] + .2 * np.roll(x[:, 1], 3)
    p = {"correlation": quality.correlation(x), "lufs_i": quality.integrated_lufs(x, RATE),
         "tp_dbfs": quality.true_peak_dbfs(x, RATE)}
    y = x.copy()
    y[:, 1] *= -1
    assert "phase_correlation" in quality._limits(x, y, RATE, p, preserve_gain=False)[0]
    x[:, 1] = np.roll(x[:, 0], 23)
    p.update(correlation=quality.correlation(x))
    y = np.repeat(x[:, :1], 2, axis=1)
    assert "phase_correlation" in quality._limits(x, y, RATE, p, preserve_gain=False)[0]


def test_late_plateau_needs_independent_support_on_same_channel_and_polarity():
    t = np.arange(4*RATE) / RATE
    wave = .59*np.sin(2*np.pi*359*t)+.14*np.sin(2*np.pi*1237*t)
    x = np.column_stack([wave, -wave]).astype("f")
    true_clip = (t >= 1.2) & (abs(wave) > .43)
    x[true_clip, 0] = np.sign(wave[true_clip]) * .43
    initial = quality.detect_hard_clip_v2(x, RATE, bits=24)[0]
    update = quality._extend_plateaus(x, RATE, 24, initial)
    assert initial.any() and update.sum() > initial.sum()
    assert not update[:, 1].any() and not update[~true_clip, 0].any()
    assert update[:, 0].sum() > .95*true_clip.sum()
    only_pos = initial & (x > 0)
    assert not quality._extend_plateaus(x, RATE, 24, only_pos)[x < 0].any()
    assert not quality._extend_plateaus(x, RATE, 24, np.zeros_like(initial)).any()
