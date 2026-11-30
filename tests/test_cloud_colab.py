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


def _tone_flac(path: Path, rate: int, amplitudes: tuple[float, ...], frames: int = 5341) -> None:
    pcm = np.sin(np.arange(frames) * 811 * 2 * np.pi / rate)
    write_flac24(path, np.column_stack([gain * pcm for gain in amplitudes]), rate)


def _write_worker_fixture_album(album: Path, task: str) -> list[Path]:
    specs = (((24000, (.2,)), (48000, (.98, -.686))) if task == 'audiosr'
             else ((12000, (.2,)), (48000, (.98, .98))))
    tracks = []
    for i, (rate, amplitudes) in enumerate(specs, 1):
        dest = album / f'{i:02} Title.flac'
        _tone_flac(dest, rate, amplitudes)
        tracks.append(dest)
    return tracks


def _install_offline_inference_guard(monkeypatch) -> None:
    real_run = subprocess.run

    def guarded_run(cmd, *args, **kwargs):
        words = [str(part) for part in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
        executable = Path(words[0]).name.lower() if words else ''
        pip_install = len(words) >= 3 and words[1] == '-m' and words[2] == 'pip'
        if executable == 'audiosr' or executable.startswith('pip') or pip_install:
            raise AssertionError('offline worker test must use explicit model seams, not hidden installs/CLI inference')
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, 'run', guarded_run)


def _worker_seams(task: str, loads: list[str], infer_calls: list[int]) -> dict:
    def forbidden_separator(*args, **kwargs):
        raise AssertionError(f'{task} must not load a stem separator')

    seams = {'_load_separator': forbidden_separator}
    if task in ('demucs', 'bs_roformer'):
        def load(which, scratch):
            loads.append(which)
            # A stem estimate deliberately inconsistent with the source: only the
            # dry residual can reconstruct the remainder. Vocals must not pump.
            def separate(stereo):
                assert stereo.dtype == np.float32
                return {k: stereo * (.7 if k == 'vocals' else 0.)
                        for k in ('bass', 'drums', 'other', 'vocals')}
            return 44100, separate

        seams['_load_separator'] = load
    elif task == 'neural_declip':
        def declip(x, sr, iterations, clip_threshold=.985, n_fft=2048):
            assert (iterations, clip_threshold, n_fft) == (3, .999, 1024)
            return x, {'iterations': iterations, 'clip_threshold': clip_threshold,
                       'n_fft': n_fft, 'clipped_samples_detected': 0}

        seams['_gpu_spectral_declip'] = declip
    elif task == 'audiosr':
        def load_audiosr():
            loads.append('audiosr')

            def infer(mono_path):
                import scipy.io

                rate, x = scipy.io.wavfile.read(mono_path)
                assert rate == 48000 and x.ndim == 1 and x.dtype == np.float32
                infer_calls.append(len(x))
                return np.pad(x, (0, 128))[None, None, :]

            return infer

        seams['_load_audiosr'] = load_audiosr
    return seams


def _execute_bound_worker(program: str, vm: Path, monkeypatch, *, transfer_bytes: int,
                          seams: dict, cuda_calls: list[bool]) -> None:
    monkeypatch.syspath_prepend(str(vm))
    tree = ast.parse(program)
    entry = tree.body.pop()
    ns = {}
    exec(compile(tree, '<worker>', 'exec'), ns)
    ns['TRANSFER_BYTES'] = transfer_bytes
    torch = SimpleNamespace(__version__='mock', version=SimpleNamespace(cuda='mock'),
                            cuda=SimpleNamespace(get_device_name=lambda n: 'offline'))

    def require_cuda():
        cuda_calls.append(True)
        return torch, None

    ns['_require_cuda'] = require_cuda
    ns.update(seams)
    ns['run_worker'].__defaults__ = (vm,)
    exec(compile(ast.Module(body=[entry], type_ignores=[]), '<entry>', 'exec'), ns)


def _run_rendered_worker(script_path: Path, vm: Path, monkeypatch, *, transfer_bytes: int,
                         seams: dict, cuda_calls: list[bool]) -> None:
    program = Path(script_path).read_text()
    tree = ast.parse(program)
    entry = tree.body[-1]
    isolated = None
    if (isinstance(entry, ast.Expr) and isinstance(entry.value, ast.Call)
            and isinstance(entry.value.func, ast.Name)
            and entry.value.func.id == 'run_isolated_audiosr'
            and len(entry.value.args) == 1 and isinstance(entry.value.args[0], ast.Constant)
            and isinstance(entry.value.args[0].value, str)):
        isolated = entry.value.args[0].value
    if isolated is None:
        _execute_bound_worker(program, vm, monkeypatch, transfer_bytes=transfer_bytes,
                              seams=seams, cuda_calls=cuda_calls)
        return

    # Execute the real bootstrap, with only the OS process boundary faked. The
    # fake uv command must carry the exact inner worker program through to the
    # same offline seam execution used by the other tasks.
    tree.body.pop()
    ns = {}
    exec(compile(tree, '<audiosr-bootstrap>', 'exec'), ns)
    uv_calls = []

    def fake_run(cmd, *args, **kwargs):
        words = [str(part) for part in cmd]
        uv_calls.append(words)
        assert kwargs.get('check') is True
        assert words[0] == '/fake-uv/uv'
        assert words[1:4] == ['run', '--isolated', '--no-project']
        assert words[4:6] == ['--python', '3.11']
        pins = [words[i + 1] for i, word in enumerate(words[:-1]) if word == '--with']
        for pin in ('audiosr==0.0.7', 'torch==2.8.0', 'torchaudio==2.8.0', 'torchvision==0.23.0'):
            assert pin in pins
        assert words[-3:-1] == ['python', '-c']
        assert words[-1] == isolated
        _execute_bound_worker(words[-1], vm, monkeypatch, transfer_bytes=transfer_bytes,
                              seams=seams, cuda_calls=cuda_calls)
        return SimpleNamespace(returncode=0, stdout='', stderr='')

    ns['shutil'] = SimpleNamespace(which=lambda name: '/fake-uv/uv' if name == 'uv' else None)
    ns['subprocess'] = SimpleNamespace(run=fake_run)
    exec(compile(ast.Module(body=[entry], type_ignores=[]), '<bootstrap-entry>', 'exec'), ns)
    assert len(uv_calls) == 1


def _offline_colab_cli(vm: Path, monkeypatch, seams: dict, cuda_calls: list[bool]):
    from rnext.cloud import colab_runner

    calls, commands = [], []

    def cli(cmd, **_):
        stage = cmd[5]
        calls.append(stage)
        commands.append(list(cmd))
        if stage == 'upload':
            shutil.copyfile(cmd[-2], vm / Path(cmd[-1]).name)
        elif stage == 'exec':
            _run_rendered_worker(Path(cmd[cmd.index('-f') + 1]), vm, monkeypatch,
                                 transfer_bytes=colab_runner.TRANSFER_BYTES,
                                 seams=seams, cuda_calls=cuda_calls)
        elif stage == 'download':
            shutil.copyfile(vm / Path(cmd[-2]).relative_to('/content'), cmd[-1])
        return SimpleNamespace(returncode=0, stdout='[colab] No active sessions found on server.', stderr='')

    cli.commands = commands
    return cli, calls


@pytest.mark.parametrize('task,kind', [
    ('demucs', 'album'), ('bs_roformer', 'album'),
    ('neural_declip', 'album'), ('neural_declip', 'file'),
    ('audiosr', 'album'), ('audiosr', 'file'),
])
def test_album_worker_delivers_native_pcm24_after_one_album_gain(tmp_path, monkeypatch, task, kind):
    """Run the rendered worker and both transfer boundaries; fake only Colab/CUDA inference."""
    from scipy.signal import resample_poly
    from rnext import features as F
    from rnext.cloud import colab_runner

    # Force both multipart directions on packed album backends, without large fixtures.
    if kind == 'album' and task in ('bs_roformer', 'neural_declip', 'audiosr'):
        monkeypatch.setattr(colab_runner, 'TRANSFER_BYTES', 4096)
    source_root, vm, out = (tmp_path / name for name in ('source', 'content', 'candidate'))
    source_root.mkdir()
    vm.mkdir()
    if kind == 'album':
        tracks = _write_worker_fixture_album(source_root, task)
        input_path = source_root
    else:
        source = source_root / '03 Loud Title.flac'
        _tone_flac(source, 48000, (.98, -.686), frames=int(48000 * 3.3))
        tracks = [source]
        input_path = source

    loads, infer_calls, cuda_calls = [], [], []
    _install_offline_inference_guard(monkeypatch)
    cli, calls = _offline_colab_cli(vm, monkeypatch, _worker_seams(task, loads, infer_calls), cuda_calls)
    extra_options = {'iterations': 3, 'clip_threshold': .999, 'n_fft': 1024} if task == 'neural_declip' else {}

    if kind == 'album' and task in ('neural_declip', 'audiosr'):
        from scripts import colab_restore

        captured = []

        def dispatch(cfg):
            result = run_colab_job(cfg, runner=cli)
            captured.append((cfg, result))
            return result

        monkeypatch.setattr(colab_restore, 'run_colab_job', dispatch)
        argv = ['--input', str(input_path), '--out-dir', str(out), '--task', task,
                '--colab-bin', '/bin/true', '--emit-arena-manifest']
        if task == 'neural_declip':
            argv += ['--iterations', '3', '--clip-threshold', '.999', '--n-fft', '1024']
        assert colab_restore.main(argv) == 0
        (cfg, result), = captured
        assert cfg.extra_options == extra_options
    else:
        result = run_colab_job(
            ColabJobConfig(input_path, out, task=task, colab_bin='/bin/true', extra_options=extra_options),
            runner=cli,
        )

    assert result.sessions_clean_after and calls[-2:] == ['stop', 'sessions']
    assert calls.count('new') == calls.count('exec') == 1
    assert loads == ([task] if task in ('demucs', 'bs_roformer', 'audiosr') else [])
    assert cuda_calls
    if task == 'audiosr':
        assert len(infer_calls) == (3 if kind == 'album' else 2)  # one inference per channel
    uploads = [cmd for cmd in cli.commands if cmd[5] == 'upload']
    if kind == 'file':
        assert len(uploads) == 2
        assert Path(uploads[-1][-2]).name == uploads[-1][-1].rsplit('/', 1)[-1] == 'mr_album.zip'
    elif task in ('bs_roformer', 'neural_declip', 'audiosr'):
        assert calls.count('upload') > 2 and calls.count('download') > len(tracks) + 1

    report = result.manifest['colab_metadata']
    gain = 10 ** (report['album_headroom']['album_gain_db'] / 20)
    assert 0 < gain < 1
    for path in tracks:
        output_name = path.name if kind == 'album' else f'{path.stem}_{task}.flac'
        dest = out / output_name
        assert dest.read_bytes()[:4] == b'fLaC'
        assert F.ffprobe_audio(str(dest))['bps'] == 24
        row = report['tracks'][path.name]
        assert row['output_name'] == output_name
        assert row['input_sha256'] == sha256_file(path)
        assert row['output_sha256'] == sha256_file(dest)
        assert row['output_bytes'] == dest.stat().st_size
        mix, sr = F.decode_f32(str(path), channels=None, strict=True)
        pcm, decoded_rate = F.decode_f32(str(dest), channels=None, strict=True)
        expected = mix.astype(np.float64)
        expected_rate = sr
        if task == 'audiosr':
            expected = resample_poly(expected, 2, 1, axis=0) if sr == 24000 else expected
            expected_rate = 48000
        assert decoded_rate == expected_rate and pcm.shape == expected.shape
        assert np.max(abs(pcm - expected * gain)) <= 1. / 8388608
        assert np.isfinite(pcm).all()
        assert np.any((pcm * 8388608).astype(np.int32) % 256 != 0)  # not PCM16 padded to 24
        assert row['delivery_qc']['tp_dbfs'] <= -1

    if kind == 'file':
        dest = out / f'{tracks[0].stem}_{task}.flac'
        assert result.output_audio_path == str(dest)
        assert report['input_sha256'] == sha256_file(tracks[0])
        assert report['output_sha256'] == sha256_file(dest)
        pcm, decoded_rate = F.decode_f32(str(dest), channels=None, strict=True)
        assert report['sample_rate'] == decoded_rate
        assert report['channels'] == pcm.shape[1]
        assert report['num_frames'] == len(pcm)
        assert result.manifest['input']['sha256'] == sha256_file(tracks[0])
        output_entry = next(row for row in result.manifest['outputs'] if row['name'] == dest.name)
        assert output_entry['sha256'] == sha256_file(dest)
        assert result.manifest['metrics_before'] is not None
        assert result.manifest['metrics_after'] is not None
        assert result.manifest['metrics_delta'] is not None
        assert result.manifest['metrics_after']['artifacts']['passed'] is True
    else:
        assert result.output_audio_path is None

    if kind == 'album' and task in ('neural_declip', 'audiosr'):
        from scripts import eval_vs_masters as arena

        receipt = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
        for key in ('task', 'gpu', 'session', 'drive_uri', 'colab_metadata', 'sessions_clean_after'):
            assert key in receipt
        assert receipt['task'] == task and receipt['colab_metadata']['status'] == 'ok'
        assert 'releases' in receipt
        _seed, plans = arena.load_manifest(out / 'manifest.json')
        plan, = plans
        candidate = f'ours_gpu_{task}'
        assert set(plan['sides']) == {'orig', 'source_baseline', candidate}
        assert plan['masters'] == ['source_baseline'] and plan['candidates'] == [candidate]
        assert plan['sides'][candidate] != plan['sides']['orig']
        indexes = {side: arena.index_side(root, side, plan['release'])
                   for side, root in plan['sides'].items()}
        assert set(indexes['orig']) == set(indexes['source_baseline']) == set(indexes[candidate]) == {1, 2}
        for number, source_path in enumerate(tracks, 1):
            assert indexes['orig'][number].read_bytes() == source_path.read_bytes()
            assert indexes['source_baseline'][number].read_bytes() == source_path.read_bytes()
            assert indexes[candidate][number].read_bytes() == (out / source_path.name).read_bytes()


@pytest.mark.parametrize('task', ['demucs', 'neural_declip', 'audiosr'])
@pytest.mark.parametrize('exception_stage,listing', [
    ('new', 'No active sessions found on server.'),
    ('stop', 'No active sessions found on server.'),
    ('exec', '[some-other-vm] Hardware: L4'),
])
def test_album_teardown_always_checks_server(tmp_path, exception_stage, listing, task):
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
            run_colab_job(ColabJobConfig(tmp_path, tmp_path / 'out', task=task, colab_bin='/bin/true'),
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


@pytest.mark.parametrize('task', ['neural_declip', 'audiosr'])
def test_neural_and_audiosr_album_dry_run_plans_are_packed_and_refuse_keep_session(tmp_path, task):
    album = tmp_path / 'album'
    album.mkdir()
    _make_wav(album / '01 First.wav', dur_s=.1)
    _make_wav(album / '02 Second.wav', dur_s=.1)

    plan = build_colab_job_plan(ColabJobConfig(album, tmp_path / 'out', task=task, dry_run=True))
    stages = [step.stage for step in plan.steps]
    assert stages == ['create_session', 'upload_features', 'upload_album', 'exec_worker',
                      'download_report', 'download_audio', 'download_audio', 'stop_session']
    assert stages.count('create_session') == stages.count('exec_worker') == 1
    assert plan.output_filename is None
    assert [dest for _, dest in plan.tracks] == ['01 First.flac', '02 Second.flac']
    assert stages.index('download_report') < stages.index('download_audio')
    with pytest.raises(ColabError, match='verified teardown'):
        build_colab_job_plan(ColabJobConfig(album, tmp_path / 'out2', task=task,
                                            keep_session=True, dry_run=True))


def test_neural_declip_option_validation_happens_before_allocation(tmp_path):
    wav = _make_wav(tmp_path / 'input.wav', dur_s=.1)

    def cfg(options, task='neural_declip'):
        return ColabJobConfig(wav, tmp_path / 'out', task=task, dry_run=True, extra_options=options)

    for options in ({'iterations': 1}, {'iterations': 64}, {'clip_threshold': .90},
                    {'clip_threshold': .999}, {'n_fft': 1024}, {'n_fft': 2048}, {'n_fft': 4096}):
        assert build_colab_job_plan(cfg(options)).task == 'neural_declip'

    invalid = [
        ({'iterations': 0}, 'iterations'), ({'iterations': -1}, 'iterations'),
        ({'iterations': 65}, 'iterations'), ({'iterations': 1.5}, 'iterations'),
        ({'iterations': True}, 'iterations'), ({'iterations': float('nan')}, 'iterations'),
        ({'clip_threshold': .899999}, 'clip_threshold'), ({'clip_threshold': .999001}, 'clip_threshold'),
        ({'clip_threshold': float('nan')}, 'clip_threshold'), ({'clip_threshold': True}, 'clip_threshold'),
        ({'n_fft': 512}, 'n_fft'), ({'n_fft': 8192}, 'n_fft'),
        ({'n_fft': 1024.0}, 'n_fft'), ({'n_fft': True}, 'n_fft'),
        ({'unknown_option': 1}, 'unknown_option'),
    ]
    for options, key in invalid:
        with pytest.raises((ColabError, ValueError)) as excinfo:
            build_colab_job_plan(cfg(options))
        assert key in str(excinfo.value)

    for key, value in (('iterations', 3), ('clip_threshold', .999), ('n_fft', 1024)):
        with pytest.raises((ColabError, ValueError)) as excinfo:
            build_colab_job_plan(cfg({key: value}, task='audiosr'))
        assert key in str(excinfo.value)


def _spectral_torch(hann_window):
    class Input(np.ndarray):
        def to(self, **_):
            return self

        def abs(self):
            return abs(np.asarray(self))

    def stft(*args, **kwargs):
        raise AssertionError('STFT must not run in this test')

    return SimpleNamespace(
        version=SimpleNamespace(cuda='12.4'),
        cuda=SimpleNamespace(get_device_properties=lambda index: SimpleNamespace(total_memory=8 * 1024**3)),
        float32=np.float32,
        from_numpy=lambda data: data.view(Input),
        stft=stft,
        hann_window=hann_window,
    )


def test_gpu_spectral_declip_clean_input_bypasses_stft_but_still_requires_cuda(monkeypatch):
    from rnext.cloud import colab_worker

    def forbidden(*args, **kwargs):
        raise AssertionError('clean input must bypass spectral STFT work')

    calls = []

    def require_cuda():
        calls.append(True)
        return _spectral_torch(forbidden), object()

    monkeypatch.setattr(colab_worker, '_require_cuda', require_cuda)
    rng = np.random.default_rng(20261130)
    x = np.clip(rng.normal(scale=.18, size=(513, 2)), -.7, .7).astype(np.float32)
    y, meta = colab_worker._gpu_spectral_declip(x, 48000, iterations=3)
    np.testing.assert_array_equal(y, x)
    assert meta['iterations'] == 3 and meta['clipped_samples_detected'] == 0
    assert meta['cuda_version'] == '12.4' and meta['vram_gb'] == pytest.approx(8.)
    assert calls == [True]

    def no_cuda():
        raise RuntimeError('CUDA unavailable')

    monkeypatch.setattr(colab_worker, '_require_cuda', no_cuda)
    with pytest.raises(RuntimeError, match='CUDA unavailable'):
        colab_worker._gpu_spectral_declip(x, 48000, iterations=3)


def test_gpu_spectral_declip_threshold_and_fft_size_control_spectral_path(monkeypatch):
    from rnext.cloud import colab_worker

    class WindowSentinel(Exception):
        pass

    windows = []

    def hann_window(n_fft, *args, **kwargs):
        windows.append(n_fft)
        raise WindowSentinel

    torch = _spectral_torch(hann_window)
    monkeypatch.setattr(colab_worker, '_require_cuda', lambda: (torch, object()))
    x = np.zeros((8192, 2), dtype=np.float32)
    x[100] = .95
    with pytest.raises(WindowSentinel):
        colab_worker._gpu_spectral_declip(x, 48000, iterations=3, clip_threshold=.90, n_fft=4096)
    assert windows == [4096]

    y, meta = colab_worker._gpu_spectral_declip(x, 48000, iterations=3, clip_threshold=.999, n_fft=4096)
    np.testing.assert_array_equal(y, x)
    assert meta['clipped_samples_detected'] == 0
    assert windows == [4096]  # no spectral work once the stricter threshold finds no clipping


def test_colab_restore_rejects_neural_flags_for_audiosr_and_dry_run_writes_no_artifacts(tmp_path, capsys):
    from scripts import colab_restore

    wav = _make_wav(tmp_path / 'single.wav', dur_s=.1)
    for flag, value in (('--iterations', '3'), ('--clip-threshold', '.999'), ('--n-fft', '1024')):
        with pytest.raises(SystemExit) as excinfo:
            colab_restore.main(['--input', str(wav), '--out-dir', str(tmp_path / 'rejected'),
                                '--task', 'audiosr', '--dry-run', flag, value])
        assert excinfo.value.code == 2
        assert not (tmp_path / 'rejected').exists()
    capsys.readouterr()

    album = tmp_path / 'dry-album'
    album.mkdir()
    _make_wav(album / '01 Dry.wav', dur_s=.1)
    out = tmp_path / 'arena-dry-run'
    assert colab_restore.main(['--input', str(album), '--out-dir', str(out), '--task', 'neural_declip',
                               '--dry-run', '--emit-arena-manifest', '--iterations', '3',
                               '--clip-threshold', '.999', '--n-fft', '1024']) == 0
    assert not out.exists()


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
    assert pipeline.main(['--local-in', str(source), '--work-dir', str(work), '--gpu-stem',
                          '--colab-auth', 'oauth2', '--colab-gpu', 'T4', '--min-cu', '25',
                          '--declip-before-stems']) == 0
    assert len(calls) == 1 and calls[0].task == 'demucs'
    cfg = calls[0]
    assert cfg.auth == 'oauth2' and cfg.gpu == 'T4' and cfg.min_cu == 25.
    assert cfg.extra_options.get('declip_before_stems') is True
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


# ---------- MR-COLAB-01: auth resolution, CU budget guard, stem recipe controls ----------


def test_resolve_colab_auth_auto_detection_env_override_and_explicit_passthrough(tmp_path, monkeypatch):
    from rnext.cloud import colab_runner

    monkeypatch.delenv('MR_COLAB_AUTH', raising=False)
    token = tmp_path / 'token.json'
    assert colab_runner.resolve_colab_auth('adc') == 'adc'
    assert colab_runner.resolve_colab_auth('oauth2') == 'oauth2'
    # Without a token cache file, auto falls back to adc.
    assert colab_runner.resolve_colab_auth('auto', token_path=token) == 'adc'
    # Garbage contents must never be read or parsed: existence alone selects oauth2.
    token.write_text('not json, definitely not a token', encoding='utf-8')
    assert colab_runner.resolve_colab_auth('auto', token_path=token) == 'oauth2'
    # MR_COLAB_AUTH steers only 'auto'; explicit strategies pass through untouched.
    monkeypatch.setenv('MR_COLAB_AUTH', 'adc')
    assert colab_runner.resolve_colab_auth('auto', token_path=token) == 'adc'
    assert colab_runner.resolve_colab_auth('oauth2') == 'oauth2'
    monkeypatch.setenv('MR_COLAB_AUTH', 'oauth2')
    assert colab_runner.resolve_colab_auth('auto', token_path=tmp_path / 'absent') == 'oauth2'
    assert colab_runner.resolve_colab_auth('adc') == 'adc'
    with pytest.raises(ColabError, match='unsupported auth'):
        colab_runner.resolve_colab_auth('kerberos')
    monkeypatch.setenv('MR_COLAB_AUTH', 'bogus')
    with pytest.raises(ColabError, match='MR_COLAB_AUTH'):
        colab_runner.resolve_colab_auth('auto', token_path=token)


def test_build_plan_resolves_auto_auth_without_touching_token_contents(tmp_path, monkeypatch):
    monkeypatch.delenv('MR_COLAB_AUTH', raising=False)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    wav = _make_wav(tmp_path / 'synth.wav', dur_s=.5)
    cfg = ColabJobConfig(input_path=wav, out_dir=tmp_path / 'out', task='gpu_smoke', auth='auto', dry_run=True)
    plan = build_colab_job_plan(cfg)
    assert plan.auth == 'adc'
    cache = tmp_path / '.config' / 'colab-cli'
    cache.mkdir(parents=True)
    (cache / 'token.json').write_text('garbage contents', encoding='utf-8')
    plan = build_colab_job_plan(cfg)
    assert plan.auth == 'oauth2'
    assert plan.post_check_cmd[-3:] == ['--auth', 'oauth2', 'sessions']
    create = next(s for s in plan.steps if s.stage == 'create_session')
    assert create.cmd[create.cmd.index('--auth') + 1] == 'oauth2'


def test_query_compute_units_parses_balance_and_ignores_keyring_stderr():
    from rnext.cloud import colab_runner

    seen = []

    def runner(cmd, **kwargs):
        seen.append(list(cmd))
        return SimpleNamespace(
            returncode=0,
            stdout='[colab] Current balance: 2751.52 compute units\n',
            stderr='WARNING keyring.backends: headless OS keyring unavailable\n',
        )

    balance = colab_runner.query_compute_units(auth='adc', colab_bin='/bin/true', runner=runner)
    assert balance == pytest.approx(2751.52)
    cmd, = seen
    assert cmd[-1] == 'usage'
    assert cmd[cmd.index('--auth') + 1] == 'adc'

    def failing(cmd, **kwargs):
        return SimpleNamespace(returncode=1, stdout='', stderr='auth error')

    with pytest.raises(ColabError, match='colab usage failed'):
        colab_runner.query_compute_units(auth='adc', colab_bin='/bin/true', runner=failing)

    def noise(cmd, **kwargs):
        return SimpleNamespace(returncode=0, stdout='no balance line here', stderr='')

    with pytest.raises(ColabError, match='compute-unit balance'):
        colab_runner.query_compute_units(auth='adc', colab_bin='/bin/true', runner=noise)


def test_sessions_confirmation_parses_stdout_only_and_tolerates_keyring_stderr():
    # Keyring noise on stderr mentioning the session name must not block teardown confirmation.
    def runner(cmd, **kwargs):
        if 'sessions' in cmd:
            return SimpleNamespace(returncode=0, stdout='[other-vm] Hardware: T4  RUNNING',
                                   stderr='keyring error while reading mr-mine credentials')
        return SimpleNamespace(returncode=0, stdout='stopped', stderr='')

    assert ensure_session_stopped('mr-mine', colab_bin='/bin/true', runner=runner) is True


def test_min_cu_validation_rejects_bad_values(tmp_path):
    wav = _make_wav(tmp_path / 'synth.wav', dur_s=.5)
    for bad in (-1., float('nan'), float('inf'), '100'):
        with pytest.raises(ColabError, match='min_cu'):
            build_colab_job_plan(ColabJobConfig(input_path=wav, out_dir=tmp_path / 'out',
                                                task='gpu_smoke', dry_run=True, min_cu=bad))


def test_min_cu_fails_fast_before_vm_allocation(tmp_path):
    wav = _make_wav(tmp_path / 'synth.wav', dur_s=4.)
    calls = []

    def runner(cmd, **kwargs):
        calls.append(list(cmd))
        if 'usage' in cmd:
            return SimpleNamespace(returncode=0, stdout='Current balance: 42.5 compute units', stderr='')
        return SimpleNamespace(returncode=0, stdout='No active sessions found on server.', stderr='')

    with pytest.raises(ColabError, match='compute units'):
        run_colab_job(
            ColabJobConfig(input_path=wav, out_dir=tmp_path / 'out', task='gpu_smoke',
                           colab_bin='/bin/true', min_cu=100.),
            runner=runner,
        )
    usages = [c for c in calls if 'usage' in c]
    assert len(usages) == 1
    assert '--config' in usages[0]
    assert not any('new' in c for c in calls)
    assert not (tmp_path / 'out' / 'manifest.json').exists()


def test_min_cu_records_cu_before_after_delta_in_manifest(tmp_path):
    wav = _make_wav(tmp_path / 'synth.wav', dur_s=4.)
    out_dir = tmp_path / 'out'
    input_sha = sha256_file(wav)
    balances = iter((500., 487.25))
    calls = []

    def runner(cmd, **kwargs):
        calls.append(list(cmd))
        if 'usage' in cmd:
            return SimpleNamespace(returncode=0, stdout=f'Current balance: {next(balances)} compute units',
                                   stderr='keyring headless warning')
        if 'download' in cmd and cmd[-1].endswith(SMOKE_OUTPUT):
            _download_flac(cmd[-1])
            return SimpleNamespace(returncode=0, stdout='ok', stderr='')
        if 'download' in cmd and cmd[-1].endswith('worker_report.json'):
            out_sha = sha256_file(out_dir / SMOKE_OUTPUT)
            Path(cmd[-1]).write_text(json.dumps({
                'task': 'gpu_smoke', 'status': 'ok', 'gpu_name': 'Tesla T4', 'cuda_available': True,
                'input_sha256': input_sha, 'output_sha256': out_sha,
            }), encoding='utf-8')
            return SimpleNamespace(returncode=0, stdout='ok', stderr='')
        if 'sessions' in cmd:
            return SimpleNamespace(returncode=0, stdout='[colab] No active sessions found on server.', stderr='')
        return SimpleNamespace(returncode=0, stdout='ok', stderr='')

    res = run_colab_job(
        ColabJobConfig(input_path=wav, out_dir=out_dir, task='gpu_smoke', colab_bin='/bin/true', min_cu=100.),
        runner=runner,
    )
    assert res.executed
    usages = [i for i, c in enumerate(calls) if 'usage' in c]
    assert len(usages) == 2
    # The pre-flight balance check ran before the VM was allocated; the post-run one after.
    news = [i for i, c in enumerate(calls) if 'new' in c]
    assert len(news) == 1 and usages[0] < news[0] < usages[1]
    assert res.manifest['cu_before'] == pytest.approx(500.)
    assert res.manifest['cu_after'] == pytest.approx(487.25)
    assert res.manifest['cu_delta'] == pytest.approx(12.75)
    on_disk = json.loads((out_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert on_disk['cu_delta'] == pytest.approx(12.75)


def test_validate_stem_options_defaults_clamps_and_rejections():
    from rnext.cloud import colab_worker

    defaults = colab_worker.validate_stem_options(None)
    assert defaults == {
        'declip_before_stems': False,
        'declip_engine': 'aspade_v2',
        'drums_punch_db': 2.0,
        'other_expand_strength': 0.35,
        'ceiling_dbtp': -1.0,
    }
    clamped = colab_worker.validate_stem_options(
        {'drums_punch_db': 9., 'other_expand_strength': -2., 'ceiling_dbtp': -20.})
    assert clamped['drums_punch_db'] == 3.
    assert clamped['other_expand_strength'] == 0.
    assert clamped['ceiling_dbtp'] == -6.
    clamped_hi = colab_worker.validate_stem_options({'other_expand_strength': 4., 'ceiling_dbtp': -.001})
    assert clamped_hi['other_expand_strength'] == 1.
    assert clamped_hi['ceiling_dbtp'] == pytest.approx(-.1)
    for bad in ({'declip_engine': 'kernel'}, {'unknown_knob': 1}, {'declip_before_stems': 'yes'},
                {'drums_punch_db': 'loud'}, {'declip_engine': 'current_snapshot'},
                {'ceiling_dbtp': float('nan')}):
        with pytest.raises(ValueError):
            colab_worker.validate_stem_options(bad)


def test_render_worker_script_embeds_validated_stem_options():
    src = render_worker_script(task='demucs', input_filename='a.wav', output_filename='a.flac',
                               extra_options={'declip_before_stems': True, 'drums_punch_db': 99.})
    assert '"declip_before_stems": true' in src
    assert '"drums_punch_db": 3.0' in src
    with pytest.raises(ValueError):
        render_worker_script(task='demucs', input_filename='a.wav', output_filename='a.flac',
                             extra_options={'declip_engine': 'bogus'})


def test_invalid_stem_extra_options_fail_before_vm_allocation(tmp_path):
    album = tmp_path / 'album'
    album.mkdir()
    _make_wav(album / '01.wav', dur_s=.1)
    calls = []

    def runner(cmd, **kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='No active sessions found on server.', stderr='')

    with pytest.raises((ValueError, ColabError)):
        run_colab_job(
            ColabJobConfig(album, tmp_path / 'out', task='demucs', colab_bin='/bin/true',
                           extra_options={'declip_engine': 'bogus'}),
            runner=runner,
        )
    assert not any('new' in c for c in calls)


def test_restore_stem_honors_punch_and_expand_recipe_controls():
    from rnext.cloud.colab_worker import restore_stem

    sr = 16000
    t = np.arange(sr) / sr
    gate = np.where(t % .25 < .035, 1., .1)
    sig = .1 * (np.sin(2*np.pi*100*t) + np.sin(2*np.pi*3600*t)) * gate
    x = np.column_stack((sig, .8 * sig))
    # Zero punch: drums pass through unchanged.
    np.testing.assert_array_equal(restore_stem('drums', x, sr, punch_db=0.), x)
    # The +3 dB cap boosts transients more than the default +2 dB cap.
    assert abs(restore_stem('drums', x, sr, punch_db=3.)).max() > abs(restore_stem('drums', x, sr)).max()
    # Zero expand strength: bass/other pass through unchanged.
    np.testing.assert_allclose(restore_stem('other', x, sr, expand_strength=0.), x, atol=1e-12, rtol=0)
    np.testing.assert_allclose(restore_stem('bass', x, sr, expand_strength=0.), x, atol=1e-12, rtol=0)
    # Vocals stay untouched regardless of recipe controls.
    np.testing.assert_array_equal(restore_stem('vocals', x, sr, punch_db=3., expand_strength=1.), x)


def test_pre_stem_declip_repairs_clipped_mix_before_separation(tmp_path, monkeypatch):
    from rnext import features as F
    from rnext.cloud import colab_worker
    from rnext.dsp.album_profiler import pcm64
    from rnext.dsp.cascade_v3 import ENGINES
    from rnext.dsp.clip_detector import detect_hard_clip_v2

    sr = 8000
    t = np.arange(4 * sr) / sr
    sig = np.clip(.8 * np.sin(2 * np.pi * 220 * t), -.5, .5)
    x = np.column_stack((sig, sig))

    def run_once(options):
        scratch = tmp_path / 'scratch'
        out = tmp_path / 'out'
        for path in (scratch, out):
            if path.exists():
                shutil.rmtree(path)
            path.mkdir()
        (scratch / 'audio').mkdir()
        src = scratch / 'audio' / '01 clipped.flac'
        write_flac24(src, x, sr)
        # Decode the exact bytes the worker will decode, before the run unlinks the source.
        decoded, rate = F.decode_f32(str(src), channels=None, strict=True)
        captured = {}

        def fake_load(task, scratch_dir):
            def separate(stereo):
                captured['peak'] = float(abs(stereo).max())
                z = np.zeros_like(stereo)
                return {'vocals': stereo.copy(), 'drums': z, 'bass': z.copy(), 'other': z.copy()}
            return sr, separate

        monkeypatch.setattr(colab_worker, '_load_separator', fake_load)
        meta = colab_worker._restore_album('demucs', [('01 clipped.flac', '01 clipped.flac')],
                                           scratch, out, F, options)
        return meta, captured, out, decoded, rate

    # Control: without the option the separator sees the clipped plateau as-is.
    meta0, cap0, _, _, _ = run_once(None)
    assert cap0['peak'] == pytest.approx(.5, abs=2e-3)
    assert 'pre_stem_declip' not in meta0['tracks']['01 clipped.flac']

    # Enabled: hard clipping is repaired BEFORE separation, so the separator
    # input overshoots the .5 clip level and the report records the repair.
    meta, cap, out, decoded, rate = run_once({'declip_before_stems': True})
    row = meta['tracks']['01 clipped.flac']
    info = row['pre_stem_declip']
    assert info['engine'] == 'aspade_v2'
    assert info['masked_samples'] > 0
    assert cap['peak'] > .55

    # Exact-residual delivery with identity separation: the output IS the declipped
    # mix times the album gain, within one 24-bit LSB after the FLAC round trip.
    mix = pcm64(decoded, rate)
    mask, _diagnosis = detect_hard_clip_v2(mix, rate, bits=24)
    assert mask.any()
    expected, _repair = ENGINES['aspade_v2'](mix, rate, mask)
    gain = 10 ** (meta['album_headroom']['album_gain_db'] / 20)
    delivered, rate2 = F.decode_f32(str(out / '01 clipped.flac'), channels=None, strict=True)
    assert rate2 == rate and delivered.shape == expected.shape
    assert np.max(abs(delivered - expected * gain)) <= 1. / 8388608
    # And the declipped delivery differs from the clipped input: repair actually happened.
    assert np.max(abs(delivered - mix.astype(np.float64) * gain)) > 1e-3


def test_thin_cli_colab_auth_gpu_min_cu_and_declip_flags(tmp_path):
    wav = _make_wav(tmp_path / 'cli_flags.wav', dur_s=.5)
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO / 'scripts' / 'colab_restore.py'),
            '--input', str(wav),
            '--out-dir', str(tmp_path / 'out'),
            '--task', 'demucs',
            '--colab-auth', 'oauth2',
            '--colab-gpu', 'T4',
            '--min-cu', '5',
            '--declip-before-stems',
            '--dry-run',
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data['plan']['auth'] == 'oauth2'
    assert data['plan']['gpu'] == 'T4'

    # The declip flag is meaningless for non-stem tasks: fail fast instead of ignoring it.
    proc2 = subprocess.run(
        [
            sys.executable,
            str(REPO / 'scripts' / 'colab_restore.py'),
            '--input', str(wav),
            '--out-dir', str(tmp_path / 'out2'),
            '--task', 'gpu_smoke',
            '--declip-before-stems',
            '--dry-run',
        ],
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 2

    # Backward-compatible --auth/--gpu spellings still work.
    proc3 = subprocess.run(
        [
            sys.executable,
            str(REPO / 'scripts' / 'colab_restore.py'),
            '--input', str(wav),
            '--out-dir', str(tmp_path / 'out3'),
            '--task', 'gpu_smoke',
            '--auth', 'adc',
            '--gpu', 'T4',
            '--dry-run',
        ],
        capture_output=True,
        text=True,
    )
    assert proc3.returncode == 0, proc3.stderr
    assert json.loads(proc3.stdout)['plan']['auth'] == 'adc'
