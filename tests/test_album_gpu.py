"""Exercise the T4 preflight, bounded deadline and per-album reservation with no VM."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rnext.album import gpu, quality
from rnext.album.store import State
from rnext.cloud import colab_runner, colab_worker
from rnext.dsp.neural import self_supervised, validation_clip, validation_errors


def process(text="", rc=0):
    return SimpleNamespace(returncode=rc, stdout=text, stderr="")


def test_cli_notice_does_not_mask_active_sessions():
    notice = "[colab] A new version of Colab CLI is available: 0.1\n[colab] Run 'colab update' to update.\n"
    def check(body):
        return colab_runner.check_active_sessions(colab_bin="/bin/true",
            runner=lambda *a, **kw: process(notice + body))[0]
    assert check("[colab] No active sessions found on server.")
    assert not check("[?] another-user")
    assert not check("No active sessions\n[?] another-user")
    assert not check("")


def test_neural_clean_bypasses_training_and_spectral_opts():
    x = np.linspace(-.6, .6, 16000).reshape(-1, 1)
    y, info = self_supervised(x, 16000, None, None)
    np.testing.assert_array_equal(x, y)
    assert not info["validated"] and info["steps"] == 0
    options = {"self_supervised": True}
    assert colab_worker.validate_task_options("neural_declip", options)["iterations"] == 12
    with pytest.raises(ValueError):
        colab_worker.validate_task_options("neural_declip", dict(options, n_fft=1024))


def test_one_transient_cannot_overrule_consistent_cpu_wins():
    cpu = np.array([10.] + [1.] * 15)
    lucky = np.array([0.] + [1.2] * 15)
    assert lucky.sum() < .95 * cpu.sum()
    assert not quality._stable_improvement(cpu, lucky)
    one_winner = np.array([0., 6.] + [.8] * 14)
    assert not quality._stable_improvement(cpu, one_winner)
    assert quality._stable_improvement(cpu, cpu*.8)
    assert not quality._stable_improvement(cpu, np.full_like(cpu, np.nan))
    assert not quality._stable_improvement(cpu, np.zeros(2))
    assert not quality._stable_improvement(np.array([10., 0., 0., 0.]), np.zeros(4))


def test_stable_neural_advantage_needs_consistent_block_evidence(monkeypatch):
    x = np.full((20000, 1), .45, dtype=np.float32)
    x[100:300] = .5
    mask = x == .5
    target, test, score, _ = validation_clip(x, mask, .5)
    errors = validation_errors(target, score, (target + test) / 2)
    assert errors.shape == (16,)
    np.testing.assert_allclose(errors.sum(), np.square(target-test).sum()*.25, rtol=1e-6)
    info = {"validated": True, "level": .5, "clipped_samples_detected": 200,
            "validation_samples": int(score.sum()), "validation_mse_ratio": .25}
    args = (x, mask, 44100, "worker.flac", {"neural_declip": info}, 0.)
    budgets = []

    def proxy(x, *args, iterations):
        budgets.append(iterations)
        return x, {}

    monkeypatch.setattr(quality, "multiscale_declip", proxy)
    monkeypatch.setattr(quality, "decode", lambda path: (x + mask*.125, 44100))
    for invalid in ([], (errors * .5).tolist(), [-1.] * 16):
        info["validation_block_sse"] = invalid
        y, decision = quality._select_learned(*args)
        assert y is None and decision["reason"] == "unstable_validation_advantage"
    info["validation_block_sse"] = errors.tolist()
    y, decision = quality._select_learned(*args, iterations=640)
    assert budgets == [400, 400, 400, 640]
    assert decision["selection"] == "neural"
    np.testing.assert_array_equal(y[~mask], x[~mask])
    assert np.all(y[mask] == .625)


def test_budget_runner_bounds_and_recovers_only_owned_session(tmp_path, monkeypatch):
    calls = []
    now = [10.]
    monkeypatch.setattr(gpu.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(colab_runner, "find_colab_bin", lambda *a: "/bin/true")
    def fake(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs["timeout"] > 0
        if cmd[-1] == "usage":
            return process("Usage rate: 2.50/hr\nActive assignments: 1")
        if cmd[-1] == "sessions":
            return process("No active sessions" if any("stop" in c for c in calls) else "[mine]")
        return process()
    pending = tmp_path / "pending"
    guard = gpu._BoundedRunner(pending, gpu.MAX_CU_MICRO, fake)
    base = ["/bin/true", "--config", str(tmp_path / "sessions.json"), "--auth", "adc"]
    create = [*base, "new", "--session", "mine", "--gpu", "T4"]
    guard(create)
    assert guard.rate == 2.5
    assert json.loads(pending.read_text())["session"] == "mine"
    with pytest.raises(colab_runner.ColabError, match="only one"):
        guard(create)
    now[0] += 730.
    with pytest.raises(colab_runner.ColabError, match="exhausted"):
        guard([*base, "exec"])
    gpu.recover(pending, fake)
    assert calls[-2] == [*base, "stop", "-s", "mine"]
    assert not pending.exists()


def test_preflight_and_unknown_allocation_no_second_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_runner, "resolve_colab_auth", lambda *a: "adc")
    monkeypatch.setattr(colab_runner, "check_active_sessions", lambda **kw: (True, ""))
    balance, launches = [1.], []
    monkeypatch.setattr(colab_runner, "query_compute_units", lambda **kw: balance[0])
    def fail(config, runner):
        launches.append(config.gpu)
        raise colab_runner.ColabError("synthetic")
    monkeypatch.setattr(colab_runner, "run_colab_job", fail)
    with State(tmp_path) as store:
        def run(cap=gpu.MAX_CU_MICRO):
            return gpu.run_neural(store, "test", Path("in"), Path("out"), cap, lock_root=tmp_path)
        assert run()["reason"] == "low_balance"
        assert run(0)["status"] == "cpu"
        with pytest.raises(ValueError):
            run(gpu.MAX_CU_MICRO+1)
        balance[0] = 20
        assert run()["status"] == "cpu"
        assert run()["reason"] == "no_second_allocation"
        assert launches == ["T4"]
        assert store.spent("test", "CU") == gpu.MAX_CU_MICRO


def test_concurrent_album_uses_cpu_without_touching_live_lease(tmp_path):
    pending = tmp_path / "colab-pending.json"
    pending.write_text("{}")
    def no_external(*args, **kwargs):
        pytest.fail("busy VM must not be touched")
    with State(tmp_path / "state") as store, gpu.exclusive(tmp_path / "colab.lock"):
        gpu.recover_interrupted(lock_root=tmp_path, runner=no_external)
        outcome = gpu.run_neural(store, "job", tmp_path / "in", tmp_path / "out",
                                 gpu.MAX_CU_MICRO, lock_root=tmp_path, runner=no_external)
        assert outcome == {"status": "cpu", "reason": "colab_busy"}
        assert pending.exists() and not store.spent("job", "CU")


def test_reported_zero_cu_preserves_reservation_and_output_is_pinned(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_runner, "resolve_colab_auth", lambda *a: "adc")
    monkeypatch.setattr(colab_runner, "check_active_sessions", lambda **kw: (True, ""))
    monkeypatch.setattr(colab_runner, "query_compute_units", lambda **kw: 100.)
    calls = []
    out = tmp_path / "out"
    def completed(config, runner):
        calls.append(config.session)
        assert config.session_root == tmp_path
        out.mkdir()
        file = out / "001.flac"
        file.write_bytes(b"mock worker output")
        tracks = {"001.flac": {"output_name": file.name, "output_sha256": gpu.sha256_file(file)}}
        report = {"cuda_available": True, "gpu_name": "T4", "tracks": tracks,
                  "album_headroom": {"album_gain_db": 0.}}
        return SimpleNamespace(sessions_clean_after=True, manifest={"cu_delta": 0., "colab_metadata": report})
    monkeypatch.setattr(colab_runner, "run_colab_job", completed)
    with State(tmp_path / "state") as store:
        def run():
            return gpu.run_neural(store, "job", tmp_path / "in", out, gpu.MAX_CU_MICRO, lock_root=tmp_path)
        assert run()["status"] == run()["status"] == "gpu"
        assert store.spent("job", "CU") == gpu.MAX_CU_MICRO
        (out / "001.flac").write_bytes(b"tampered")
        assert run()["reason"] == "no_second_allocation"
        assert len(calls) == 1


def test_unconfirmed_teardown_keeps_marker_and_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_runner, "find_colab_bin", lambda *a: "/bin/true")
    pending = tmp_path / "colab-pending.json"
    pending.write_text(json.dumps({"session": "mr4", "auth": "adc", "config": str(tmp_path / "cfg")}))
    with pytest.raises(gpu.TeardownError):
        gpu.recover_interrupted(lock_root=tmp_path, runner=lambda *a, **kw: process("[busy]"))
    assert pending.exists()
