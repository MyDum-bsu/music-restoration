"""Offline unit tests for rnext.cloud.colab_runner, colab_worker, and thin CLIs."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rnext.cloud.colab_runner import (
    ColabError,
    ColabJobConfig,
    build_colab_job_plan,
    check_active_sessions,
    ensure_session_stopped,
    run_colab_job,
)
from rnext.cloud.colab_worker import VALID_TASKS, render_worker_script, write_flac24
from rnext.cloud.metrics import sha256_file

REPO = Path(__file__).resolve().parents[1]
SMOKE_OUTPUT = 'synth_gpu_smoke.flac'


def _download_flac(path):
    tone = .25 * np.sin(2 * np.pi * 440 * np.arange(4 * 44100) / 44100)
    write_flac24(Path(path), np.column_stack((tone, tone)), 44100)


def _make_wav(path: Path, sr: int = 44100, dur_s: float = 4.0) -> Path:
    t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([sig, sig], axis=1)
    pcm = np.clip(np.round(stereo * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


@pytest.mark.parametrize("task", VALID_TASKS)
def test_render_worker_script_is_valid_python_requires_cuda_and_uses_rnext_features(task: str) -> None:
    src = render_worker_script(
        task=task,
        input_filename="synthetic.wav",
        output_filename=f"synthetic_{task}.flac",
    )
    ast.parse(src)
    assert f'"task": "{task}"' in src
    assert "_require_cuda()" in src
    assert "import rnext_features as F" in src
    assert "F.decode_f32" in src
    assert 'torch.device("cpu")' not in src


def test_build_colab_job_plan_validates_inputs_and_uploads_features(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=0.5)
    cfg = ColabJobConfig(
        input_path=wav,
        out_dir=tmp_path / "out",
        task="gpu_smoke",
        gpu="T4",
        auth="adc",
        session="mr-unit-test",
        dry_run=True,
    )
    plan = build_colab_job_plan(cfg)
    assert plan.gpu == "T4"
    assert plan.auth == "adc"
    stages = [s.stage for s in plan.steps]
    assert stages == [
        "create_session",
        "upload_features",
        "upload_input",
        "exec_worker",
        "download_audio",
        "download_report",
        "stop_session",
    ]
    assert plan.steps[-1].always is True
    exec_step = next(s for s in plan.steps if s.stage == "exec_worker")
    assert "-f" in exec_step.cmd
    assert plan.post_check_cmd[-3:] == ["--auth", "adc", "sessions"]

    with pytest.raises(ColabError, match="unsupported task"):
        build_colab_job_plan(ColabJobConfig(input_path=wav, out_dir=tmp_path / "out", task="bad", dry_run=True))

    with pytest.raises(ColabError, match="unsupported GPU"):
        build_colab_job_plan(ColabJobConfig(input_path=wav, out_dir=tmp_path / "out", gpu="RTX9999", dry_run=True))

    # Two concurrent plans built in the same second get distinct default session names.
    p_a = build_colab_job_plan(ColabJobConfig(input_path=wav, out_dir=tmp_path / "a", task="gpu_smoke", dry_run=True))
    p_b = build_colab_job_plan(ColabJobConfig(input_path=wav, out_dir=tmp_path / "b", task="gpu_smoke", dry_run=True))
    assert p_a.session != p_b.session


def test_run_colab_job_isolates_cli_state_outside_out_dir_and_reads_endpoint(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=4.0)
    out_dir = tmp_path / "out_iso"
    input_sha = sha256_file(wav)
    seen_state_paths: list[Path] = []

    def isolated_runner(cmd, **kwargs):
        idx = cmd.index("--config")
        state_file = Path(cmd[idx + 1])
        seen_state_paths.append(state_file)
        # Session state (with VM token) MUST live outside out_dir!
        assert not state_file.is_relative_to(out_dir)
        if "new" in cmd:
            state_file.write_text(
                json.dumps({"shared-name": {"endpoint": "m-s-mine123"}}),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="Session READY.", stderr="")
        if 'download' in cmd and cmd[-1].endswith(SMOKE_OUTPUT):
            _download_flac(cmd[-1])
            return SimpleNamespace(returncode=0, stdout='ok', stderr='')
        if "download" in cmd and cmd[-1].endswith("worker_report.json"):
            out_sha = sha256_file(out_dir / SMOKE_OUTPUT)
            Path(cmd[-1]).write_text(
                json.dumps(
                    {
                        "task": "gpu_smoke",
                        "status": "ok",
                        "gpu_name": "Tesla T4",
                        "cuda_available": True,
                        "input_sha256": input_sha,
                        "output_sha256": out_sha,
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[?] m-s-other999 | Hardware: T4", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    res = run_colab_job(
        ColabJobConfig(
            input_path=wav,
            out_dir=out_dir,
            task="gpu_smoke",
            gpu="T4",
            session="shared-name",
            dry_run=False,
            colab_bin="/bin/true",
        ),
        runner=isolated_runner,
    )
    assert res.sessions_clean_after is True
    # Private state dir is cleaned up after confirmed VM teardown.
    assert not seen_state_paths[0].parent.exists()

    # Conversely, if our own allocated endpoint `m-s-mine123` is STILL running, stop fails!
    out_dir2 = tmp_path / "out_leaked"
    leaked_state_dirs: list[Path] = []

    def leaked_endpoint_runner(cmd, **kwargs):
        idx = cmd.index("--config")
        state_file = Path(cmd[idx + 1])
        leaked_state_dirs.append(state_file.parent)
        if "new" in cmd:
            state_file.write_text(
                json.dumps({"shared-name": {"endpoint": "m-s-mine123"}}),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="Session READY.", stderr="")
        if 'download' in cmd and cmd[-1].endswith(SMOKE_OUTPUT):
            _download_flac(cmd[-1])
            return SimpleNamespace(returncode=0, stdout='ok', stderr='')
        if "download" in cmd and cmd[-1].endswith("worker_report.json"):
            Path(cmd[-1]).write_text(json.dumps({"status": "ok"}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[?] m-s-mine123 | Hardware: T4", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with pytest.raises(ColabError, match="could not confirm Colab session"):
        run_colab_job(
            ColabJobConfig(
                input_path=wav,
                out_dir=out_dir2,
                task="gpu_smoke",
                gpu="T4",
                session="shared-name",
                dry_run=False,
                colab_bin="/bin/true",
            ),
            runner=leaked_endpoint_runner,
        )
    # Clean up test temp dir kept for failed teardown inspection.
    import shutil
    shutil.rmtree(leaked_state_dirs[0], ignore_errors=True)


def test_preserves_state_when_new_and_sessions_fail_and_locks_out_dir_across_tasks(tmp_path: Path) -> None:
    import shutil

    wav = _make_wav(tmp_path / "synth.wav", dur_s=4.0)

    # 1. Task-independent lock blocks a second task (neural_declip) when out_dir is locked.
    locked_dir = tmp_path / "locked_out"
    locked_dir.mkdir()
    (locked_dir / ".mr_colab_run.lock").write_text("other-session\n", encoding="utf-8")
    with pytest.raises(ColabError, match="already locked"):
        run_colab_job(
            ColabJobConfig(
                input_path=wav,
                out_dir=locked_dir,
                task="neural_declip",
                gpu="T4",
                dry_run=False,
                colab_bin="/bin/true",
            )
        )

    # 2. If `colab new` fails AND `colab sessions` also fails, private state file MUST be preserved.
    fail_out = tmp_path / "new_fail_out"
    seen_state: list[Path] = []

    def new_and_sessions_fail_runner(cmd, **kwargs):
        idx = cmd.index("--config")
        state_file = Path(cmd[idx + 1])
        seen_state.append(state_file)
        if "new" in cmd:
            state_file.write_text(json.dumps({"mr-s": {"endpoint": "m-s-partial"}}), encoding="utf-8")
            return SimpleNamespace(returncode=1, stdout="", stderr="history write failed")
        if "stop" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="stop failed")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="network error")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    with pytest.raises(ColabError, match="state --config"):
        run_colab_job(
            ColabJobConfig(
                input_path=wav,
                out_dir=fail_out,
                task="gpu_smoke",
                gpu="T4",
                session="mr-s",
                dry_run=False,
                colab_bin="/bin/true",
            ),
            runner=new_and_sessions_fail_runner,
        )

    assert seen_state and seen_state[0].is_file()
    assert not (fail_out / ".mr_colab_run.lock").exists()
    shutil.rmtree(seen_state[0].parent, ignore_errors=True)


def test_run_colab_job_dry_run_never_invokes_subprocess(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=0.5)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("dry_run=True must not invoke subprocess")

    res = run_colab_job(
        ColabJobConfig(
            input_path=wav,
            out_dir=tmp_path / "out",
            task="neural_declip",
            gpu="L4",
            dry_run=True,
        ),
        runner=fail_if_called,
    )
    assert res.dry_run is True
    assert res.executed is False
    assert res.manifest is None


def test_run_colab_job_refuses_to_overwrite_existing_artifacts(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=0.5)
    for filename in (SMOKE_OUTPUT, 'worker_report.json', 'manifest.json', '_mr_colab_worker_gpu_smoke.py'):
        out_dir = tmp_path / f"out_{filename}"
        out_dir.mkdir()
        prior = out_dir / filename
        prior.write_bytes(b"precious-prior-output")

        with pytest.raises(ColabError, match="refusing to overwrite existing output artifact"):
            run_colab_job(
                ColabJobConfig(
                    input_path=wav,
                    out_dir=out_dir,
                    task="gpu_smoke",
                    gpu="T4",
                    dry_run=False,
                    colab_bin="/bin/true",
                )
            )
        assert prior.read_bytes() == b"precious-prior-output"


def test_run_colab_job_end_to_end_mocked_uploads_only_run_artifacts(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=4.0)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    unrelated = out_dir / "unrelated_note.txt"
    unrelated.write_text("do not upload", encoding="utf-8")

    input_sha = sha256_file(wav)
    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if 'download' in cmd and cmd[-1].endswith(SMOKE_OUTPUT):
            _download_flac(cmd[-1])
            return SimpleNamespace(returncode=0, stdout='downloaded', stderr='')
        if "download" in cmd and cmd[-1].endswith("worker_report.json"):
            out_sha = sha256_file(out_dir / SMOKE_OUTPUT)
            Path(cmd[-1]).write_text(
                json.dumps(
                    {
                        "task": "gpu_smoke",
                        "status": "ok",
                        "gpu_name": "Tesla T4",
                        "cuda_available": True,
                        "elapsed_s": 1.23,
                        "input_sha256": input_sha,
                        "output_sha256": out_sha,
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="downloaded", stderr="")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[colab] No active sessions found on server.", stderr="")
        if "check" in cmd:
            # Lock must STILL be held during post-run Drive upload & check!
            assert (out_dir / ".mr_colab_run.lock").is_file()
            return SimpleNamespace(returncode=0, stdout="", stderr="1 matching files")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    res = run_colab_job(
        ColabJobConfig(
            input_path=wav,
            out_dir=out_dir,
            task="gpu_smoke",
            gpu="T4",
            session="mr-mock-01",
            dry_run=False,
            drive_subpath="smoke/mock-01",
            colab_bin="/bin/true",
            rclone_bin="/bin/true",
        ),
        runner=fake_runner,
    )
    assert not (out_dir / ".mr_colab_run.lock").exists()
    assert res.executed is True
    assert res.sessions_clean_after is True
    assert len(res.drive_transfers) == 3
    assert all(t.verified is True for t in res.drive_transfers)
    uploaded_names = {Path(t.local_path).name for t in res.drive_transfers}
    assert uploaded_names == {SMOKE_OUTPUT, 'worker_report.json', 'manifest.json'}
    assert "unrelated_note.txt" not in uploaded_names
    assert res.manifest is not None
    assert res.manifest["colab_metadata"]["gpu_name"] == "Tesla T4"
    assert res.manifest["drive_uri"].endswith("/smoke/mock-01")
    assert any("stop" in c and "mr-mock-01" in c for c in calls)


def test_session_check_nonzero_or_unlabelled_vm_fails_stop_confirmation(tmp_path: Path) -> None:
    def auth_err_runner(cmd, **kwargs):
        return SimpleNamespace(returncode=1, stdout="", stderr="auth failed")

    with pytest.raises(ColabError, match="colab sessions failed"):
        check_active_sessions(colab_bin="/bin/true", runner=auth_err_runner)

    assert ensure_session_stopped("mr-s1", colab_bin="/bin/true", runner=auth_err_runner) is False

    # Unlabelled active VM shown as `[?] endpoint ...` or `?` must NOT be treated as confirmed stopped!
    def unlabelled_vm_runner(cmd, **kwargs):
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[?] endpoint m-s-abc123  T4  RUNNING", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    assert ensure_session_stopped("mr-s1", colab_bin="/bin/true", runner=unlabelled_vm_runner) is False

    # Non-zero exit from `stop` must STILL call `ensure_session_stopped` and fail confirmation.
    wav = _make_wav(tmp_path / "synth.wav", dur_s=4.0)
    out_dir = tmp_path / "out"
    stop_fail_calls: list[list[str]] = []

    def stop_fail_runner(cmd, **kwargs):
        stop_fail_calls.append(list(cmd))
        if 'download' in cmd and cmd[-1].endswith(SMOKE_OUTPUT):
            _download_flac(cmd[-1])
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if "download" in cmd and cmd[-1].endswith("worker_report.json"):
            Path(cmd[-1]).write_text(json.dumps({"status": "ok"}), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if "stop" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="stop failed")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[colab] No active sessions found on server.", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with pytest.raises(ColabError, match="could not confirm Colab session"):
        run_colab_job(
            ColabJobConfig(
                input_path=wav,
                out_dir=out_dir,
                task="gpu_smoke",
                gpu="T4",
                session="mr-stop-fail",
                dry_run=False,
                colab_bin="/bin/true",
            ),
            runner=stop_fail_runner,
        )
    assert any("sessions" in c for c in stop_fail_calls)


def test_run_colab_job_rejects_mismatched_worker_report_hash(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=4.0)
    out_dir = tmp_path / "out"

    def bad_hash_runner(cmd, **kwargs):
        if 'download' in cmd and cmd[-1].endswith(SMOKE_OUTPUT):
            _download_flac(cmd[-1])
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if "download" in cmd and cmd[-1].endswith("worker_report.json"):
            Path(cmd[-1]).write_text(
                json.dumps(
                    {
                        "task": "gpu_smoke",
                        "status": "ok",
                        "cuda_available": True,
                        "input_sha256": "deadbeef",
                        "output_sha256": "deadbeef",
                    }
                ),
                encoding="utf-8",
            )
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[colab] No active sessions found on server.", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with pytest.raises(ColabError, match="input_sha256 mismatch"):
        run_colab_job(
            ColabJobConfig(
                input_path=wav,
                out_dir=out_dir,
                task="gpu_smoke",
                gpu="T4",
                session="mr-bad-hash",
                dry_run=False,
                colab_bin="/bin/true",
            ),
            runner=bad_hash_runner,
        )


def test_auto_stop_fires_even_when_worker_exec_fails(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "synth.wav", dur_s=4.0)
    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if "exec" in cmd:
            return SimpleNamespace(returncode=1, stdout="", stderr="CUDA OOM")
        if "sessions" in cmd:
            return SimpleNamespace(returncode=0, stdout="[colab] No active sessions found on server.", stderr="")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with pytest.raises(ColabError, match="Colab stage 'exec_worker' failed"):
        run_colab_job(
            ColabJobConfig(
                input_path=wav,
                out_dir=tmp_path / "out",
                task="gpu_smoke",
                gpu="T4",
                session="mr-fail-01",
                dry_run=False,
                colab_bin="/bin/true",
            ),
            runner=fake_runner,
        )

    assert any("stop" in c and "mr-fail-01" in c for c in calls)


def test_ensure_session_stopped_stops_dangling_session() -> None:
    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):
        calls.append(list(cmd))
        if "sessions" in cmd and len(calls) == 1:
            return SimpleNamespace(returncode=0, stdout="mr-dangling  T4", stderr="")
        if "stop" in cmd:
            return SimpleNamespace(returncode=0, stdout="stopped", stderr="")
        return SimpleNamespace(returncode=0, stdout="[colab] No active sessions found on server.", stderr="")

    assert ensure_session_stopped("mr-dangling", colab_bin="/bin/true", runner=fake_runner) is True
    assert any("stop" in c and "mr-dangling" in c for c in calls)


def test_thin_cli_dry_run_scripts(tmp_path: Path) -> None:
    wav = _make_wav(tmp_path / "cli_test.wav", dur_s=0.5)
    p1 = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "colab_restore.py"),
            "--input",
            str(wav),
            "--out-dir",
            str(tmp_path / "out"),
            "--task",
            "gpu_smoke",
            "--gpu",
            "T4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data1 = json.loads(p1.stdout)
    assert data1["dry_run"] is True
    assert data1["plan"]["gpu"] == "T4"
    assert any(s["stage"] == "stop_session" for s in data1["plan"]["steps"])

    p2 = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "drive_sync.py"),
            "upload",
            str(wav),
            "smoke/cli-test",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    data2 = json.loads(p2.stdout)
    assert data2["dry_run"] is True
    assert data2["executed"] is False


def test_album_inputs_packed_once_and_stopped_on_exception(tmp_path):
    from zipfile import ZipFile

    album = tmp_path / 'Originals'
    album.mkdir()
    tracks = [_make_wav(album / f'{n:02} Song.wav', dur_s=.1) for n in (1, 2)]
    calls = []

    def runner(cmd, **_):
        stage = cmd[5]
        calls.append(stage)
        if stage == 'upload' and cmd[-1].endswith('.zip'):
            with ZipFile(cmd[-2]) as pack:
                for path in tracks:
                    assert pack.read('audio/' + path.name) == path.read_bytes()
                assert 'rnext/dsp/cascade_v3.py' in pack.namelist()
        if stage == 'exec':
            raise OSError('lost worker connection')
        return SimpleNamespace(returncode=0, stdout='No active sessions found on server.', stderr='')

    cfg = ColabJobConfig(album, tmp_path / 'gpu', task='demucs', colab_bin='/bin/true')
    with pytest.raises(OSError, match='lost worker connection'):
        run_colab_job(cfg, runner=runner)
    assert calls == ['new', 'upload', 'upload', 'exec', 'stop', 'sessions']


def test_separator_input_stays_float32_with_double_precision_resampling(monkeypatch):
    from functools import partial
    from scipy import signal
    from rnext.cloud.colab_worker import _native_stems

    # 48 kHz -> 44.1 kHz uses a 147:160 polyphase filter. Supply the FIR in
    # float64 to exercise promotion independently of SciPy's default tap dtype.
    taps = signal.firwin(3201, 1 / 160, window=('kaiser', 5.0))
    monkeypatch.setattr(signal, 'resample_poly', partial(signal.resample_poly, window=taps))
    mix = np.ones((480, 2), dtype=np.float64)

    def separate(stereo):
        assert stereo.shape == (441, 2)
        assert stereo.dtype == np.float32
        return {'vocals': stereo}

    assert _native_stems(mix, 48000, 44100, separate)['vocals'].shape == mix.shape


@pytest.mark.parametrize('task', ['demucs', 'bs_roformer'])
def test_album_worker_delivers_native_pcm24_after_one_album_gain(tmp_path, monkeypatch, task):
    """Run the rendered worker and both transfer boundaries; fake only Colab/CUDA inference."""
    from rnext import features as F

    from rnext.cloud import colab_runner
    # Force both multipart directions on one backend, without large fixtures.
    if task == 'bs_roformer':
        monkeypatch.setattr(colab_runner, 'TRANSFER_BYTES', 4096)
    album, vm, out = (tmp_path / name for name in ('album', 'content', 'candidate'))
    album.mkdir()
    vm.mkdir()
    for i, rate in enumerate((12000, 48000), 1):
        # Different native grids; the second track forces album attenuation.
        pcm = (.2 if i == 1 else .98) * np.sin(np.arange(5341) * 811 * 2 * np.pi / rate)
        write_flac24(album / f'{i:02} Title.flac', np.tile(pcm[:, None], (1, i)), rate)

    calls = []
    loads = []
    def load(which, scratch):
        loads.append(which)
        # A stem estimate deliberately inconsistent with the source: only the
        # dry residual can reconstruct the remainder. Vocals must not pump.
        def separate(stereo):
            assert stereo.dtype == np.float32
            return {k: stereo * (.7 if k == 'vocals' else 0.)
                    for k in ('bass', 'drums', 'other', 'vocals')}
        return 44100, separate

    def cli(cmd, **_):
        stage = cmd[5]
        calls.append(stage)
        if stage == 'upload':
            shutil.copyfile(cmd[-2], vm / Path(cmd[-1]).name)
        elif stage == 'exec':
            monkeypatch.syspath_prepend(str(vm))
            tree = ast.parse(Path(cmd[cmd.index('-f') + 1]).read_text())
            entry = tree.body.pop()
            ns = {}
            exec(compile(tree, '<worker>', 'exec'), ns)
            ns['TRANSFER_BYTES'] = colab_runner.TRANSFER_BYTES
            ns['_load_separator'] = load
            ns['_require_cuda'] = lambda: (SimpleNamespace(__version__='mock', cuda=SimpleNamespace(
                get_device_name=lambda n: 'offline')), None)
            ns['run_worker'].__defaults__ = (vm,)
            exec(compile(ast.Module(body=[entry], type_ignores=[]), '<entry>', 'exec'), ns)
        elif stage == 'download':
            shutil.copyfile(vm / Path(cmd[-2]).relative_to('/content'), cmd[-1])
        return SimpleNamespace(returncode=0, stdout='[colab] No active sessions found on server.', stderr='')

    result = run_colab_job(ColabJobConfig(album, out, task=task, colab_bin='/bin/true'), runner=cli)
    assert result.sessions_clean_after and calls[-2:] == ['stop', 'sessions']
    assert calls.count('new') == calls.count('exec') == len(loads) == 1 and loads == [task]
    if task == 'bs_roformer':
        assert calls.count('upload') > 2 and calls.count('download') > 3
    report = result.manifest['colab_metadata']
    gain = 10 ** (report['album_headroom']['album_gain_db'] / 20)
    assert 0 < gain < 1
    for path in album.iterdir():
        dest = out / path.name
        assert dest.read_bytes()[:4] == b'fLaC'
        assert F.ffprobe_audio(str(dest))['bps'] == 24
        mix, sr = F.decode_f32(str(path), channels=None)
        pcm, rate = F.decode_f32(str(dest), channels=None)
        assert rate == sr and pcm.shape == mix.shape
        assert np.max(abs(pcm - mix.astype(np.float64) * gain)) <= 1./8388608
        assert np.any((pcm * 8388608).astype(np.int32) % 256 != 0)  # not PCM16 padded to 24
        assert report['tracks'][path.name]['delivery_qc']['tp_dbfs'] <= -1


@pytest.mark.parametrize('exception_stage,listing', [
    ('new', 'No active sessions found on server.'),
    ('stop', 'No active sessions found on server.'),
    ('exec', '[some-other-vm] Hardware: L4'),
])
def test_album_teardown_always_checks_server(tmp_path, exception_stage, listing):
    paths, calls = [], []
    _make_wav(tmp_path / '01.wav', dur_s=.01)

    def cli(cmd, **_):
        stage = cmd[5]
        calls.append(stage)
        paths.append(Path(cmd[2]).parent)
        if stage == exception_stage:
            raise OSError('lost connection')
        return SimpleNamespace(returncode=0, stdout=listing, stderr='')

    try:
        expected = OSError if exception_stage == 'new' else ColabError
        with pytest.raises(expected):
            run_colab_job(ColabJobConfig(tmp_path, tmp_path / 'out', task='demucs', colab_bin='/bin/true'),
                          runner=cli)
        assert calls.count('new') == 1 and calls[-2:] == ['stop', 'sessions']
        if exception_stage == 'exec':
            assert paths[0].is_dir()  # nonempty listing, even though *our* label is absent
        assert not (tmp_path / 'out/manifest.json').exists()
    finally:
        if paths:
            shutil.rmtree(paths[0], ignore_errors=True)


def test_invalid_album_never_allocates(tmp_path):
    cfg = ColabJobConfig(tmp_path, tmp_path / 'out', task='demucs', dry_run=True)
    with pytest.raises(ColabError, match='empty audio album'):
        run_colab_job(cfg, runner=pytest.fail)
    for name in ('01.wav', '01.flac'):
        (tmp_path / name).touch()
    with pytest.raises(ColabError, match='conflicting album output names'):
        run_colab_job(cfg, runner=pytest.fail)


def test_cli_gpu_arm_reaches_arena(tmp_path, monkeypatch):
    from scripts import cloud_restore_album as pipeline, spectrum_report

    source = tmp_path / 'Album'
    for dirname in ('orig', 'masters/Reference'):
        folder = source / dirname
        folder.mkdir(parents=True)
        _make_wav(folder / '01.wav', sr=12000, dur_s=4.)
    calls = []
    def offline_gpu(cfg, **kwargs):
        calls.append(cfg)
        assert cfg.input_path.name == 'orig' and not cfg.keep_session
        cfg.out_dir.mkdir()
        pipeline.wav_to_flac(cfg.input_path / '01.wav', cfg.out_dir / '01.flac')

    # Exercise the CPU cascade, decode-back QC and Arena with real FLAC files.
    # Use the worker's ffmpeg encoder at the CPU file boundary: the separate
    # `flac` CLI used by restore_safe is not required by this routing test.
    monkeypatch.setattr(pipeline.restore_safe, '_encode_to',
                        lambda pcm, sr, dest: write_flac24(dest, pcm, sr))
    monkeypatch.setattr(pipeline.colab_runner, 'run_colab_job', offline_gpu)
    monkeypatch.setattr(pipeline.drive, 'push_album', lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, 'blind_pack', lambda *args: None)
    monkeypatch.setattr(spectrum_report, 'main', lambda args: 0)
    monkeypatch.setenv('MR_STATE_DIR', str(tmp_path / 'state'))
    work = tmp_path / 'work'
    assert pipeline.main(['--local-in', str(source), '--work-dir', str(work), '--gpu-stem']) == 0
    assert len(calls) == 1 and calls[0].task == 'demucs'
    run, = (work / 'runs').iterdir()
    summary = run / 'arena' / 'summary.json'
    release, = json.loads(summary.read_text())['releases']
    assert release['masters'] == ['Reference']
    assert set(release['candidates']) == {'ours_cpu_v3', 'ours_gpu_stem'}


def test_stem_processing_is_linked_and_leaves_vocals_alone():
    from rnext.cloud.colab_worker import restore_stem

    sr = 16000
    t = np.arange(sr) / sr
    gate = np.where(t % .25 < .035, 1., .1)
    sig = .1 * (np.sin(2*np.pi*100*t) + np.sin(2*np.pi*3600*t)) * gate
    x = np.column_stack((sig, .8 * sig))
    np.testing.assert_array_equal(restore_stem('vocals', x, sr), x)
    for name in ('drums', 'bass', 'other'):
        y = restore_stem(name, x, sr)
        assert np.max(abs(y - x)) > 1e-4
        np.testing.assert_allclose(y[:, 1], .8 * y[:, 0], atol=1e-12)
        if name == 'drums':
            assert abs(y).max() > abs(x).max()  # transient boost, not just attenuation
            assert abs(y).max() <= abs(x).max() * 10**.1


def test_exact_residual_with_identity_stem_transform():
    from rnext.cloud.colab_worker import recombine_stems

    rng = np.random.default_rng(2026)
    mix = rng.normal(size=(321, 2))
    stems = {s: rng.normal(size=mix.shape).astype(np.float32)
             for s in ('bass', 'drums', 'vocals', 'other')}
    y = recombine_stems(mix, stems, lambda name, x: x)
    assert np.max(np.abs(y - mix)) < 1e-12
    delta = recombine_stems(mix, stems, lambda name, x: x * (2 if name == 'drums' else 1))
    np.testing.assert_allclose(delta - mix, stems['drums'], atol=1e-12, rtol=0)


def test_cloud_modules_have_no_hardcoded_machine_paths() -> None:
    files = [
        REPO / "rnext" / "cloud" / "__init__.py",
        REPO / "rnext" / "cloud" / "metrics.py",
        REPO / "rnext" / "cloud" / "drive.py",
        REPO / "rnext" / "cloud" / "colab_worker.py",
        REPO / "rnext" / "cloud" / "colab_runner.py",
        REPO / "scripts" / "colab_restore.py",
        REPO / "scripts" / "drive_sync.py",
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text, f"hardcoded /home/ path in {path}"
        assert "/media/" not in text, f"hardcoded /media/ path in {path}"
