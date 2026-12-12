"""Exercise actual WAVs, API schema, veto decisions and reservation races offline."""
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import wave

import numpy as np
import pytest
import requests

from rnext.album.critic import (
    MAX_USD_MICRO, MODEL, RESERVE_USD_MICRO, RESPONSES, NativeCritic, OfflineCritic,
    Pair, _comparison_window, api_key, worst_delta_pair,
)
from rnext.album.store import BudgetExceeded, State, STAGES, exclusive


@pytest.fixture
def excerpt():
    sr = 12000
    t = np.arange(sr * 40) / sr
    x = np.column_stack([np.sin(440 * 2*np.pi*t), np.sin(446 * 2*np.pi*t)]) * .31
    y = .27 * x
    y[-15*sr:, 1] += .015 * np.sin(5100 * 2*np.pi*t[-15*sr:])
    return worst_delta_pair(x, y, sr)


def test_worst_loudness_matched_stereo_not_loudest(excerpt):
    assert excerpt.info["start_seconds"] == pytest.approx(25, abs=.02)
    a, b = excerpt.info["levels_db"]
    assert abs(a-b) < .05
    for blob in (excerpt.a, excerpt.b):
        with wave.open(io.BytesIO(blob)) as wav:
            assert wav.getnchannels() == 2
            assert wav.getnframes() == wav.getframerate() * 15
    assert OfflineCritic().listen("x", excerpt)["usd_micro"] == 0
    assert not OfflineCritic({"x": ["metallic_sheen"]}).listen("x", excerpt)["accepted"]


@pytest.mark.parametrize("sr", [8000, 11025, 44100, 48000, 96000])
def test_only_one_window_can_include_both_off_grid_transients(sr):
    start, width = 17*sr + 13, 15*sr
    signal = .23*np.cos(2*np.pi*371*np.arange(33*sr + 19)/sr)
    x = np.column_stack([signal, signal]).astype("f")
    y = x.copy()
    # The extra energy cancels in mono. Both boundary samples must be kept
    # even at rates where a 10 ms hop is not an integer number of samples.
    y[[start, start + width - 1]] += np.array([.41, -.41], dtype="f")
    pair = worst_delta_pair(x, y, sr)
    assert round(pair.info["start_seconds"] * sr) == start
    assert pair.info["seconds"] == 15 and pair.info["rate"] == min(48000, sr)
    assert abs(np.diff(pair.info["levels_db"])[0]) < .1


def test_window_matches_full_energy_scan_including_last_partial_block():
    sr = 8000
    rng = np.random.default_rng(559)
    x = rng.standard_normal((725761, 2), dtype=np.float32)
    y = .48*x + rng.standard_normal(x.shape, dtype=np.float32)*.07
    width = 15*sr
    for end_event in (False, True):
        if end_event:
            y[-1, 0] += 500
        a, b = x.astype(float), y.astype(float)
        scale = np.sum(a*b) / np.sum(b*b)
        prefix = np.r_[0., np.cumsum(((a - scale*b)**2).sum(axis=1))]
        expected = np.argmax(prefix[width:] - prefix[:-width])
        assert _comparison_window(x, y, sr) == (expected, width)
        if end_event:
            assert expected == len(x) - width
    y[-1, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _comparison_window(x, y, sr)


def test_short_mono_and_silence():
    x = np.ones((300, 1)) * .2
    pair = worst_delta_pair(x, x * .75, 8000)
    assert pair.info["seconds"] == 300/8000
    with pytest.raises(ValueError, match="silence"):
        worst_delta_pair(x, x*0, 8000)
    with pytest.raises(ValueError, match="unaligned"):
        worst_delta_pair(x, x[:-1], 8000)


def key_file(tmp_path):
    key = tmp_path / "api.env"
    key.write_text("OTHER=value\nexport OPENAI_API_KEY='fake-local-key' # unused\n")
    return key


@pytest.mark.parametrize("verdict,defects,accept", [
    ("pass", [], True), ("unsure", [], False), ("pass", ["stereo_collapse"], False),
    ("flag", ["metallic_sheen", "pumping"], False), ("pass", ["bad_label"], False),
    ("invented", [], False)])
def test_wire_format_cached_adjudication(tmp_path, excerpt, verdict, defects, accept):
    calls = []
    def post(url, **kwargs):
        calls.append(url)
        assert not kwargs["allow_redirects"] and kwargs["timeout"]
        wire = kwargs["json"]
        assert wire["model"] == MODEL and not wire["store"] and wire["service_tier"] == "default"
        _, a, b = wire["input"][0]["content"]
        for part, expected in zip((a, b), (excerpt.a, excerpt.b)):
            assert part["type"] == "input_audio"
            assert base64.b64decode(part["audio_url"].split(",")[1]) == expected
        answer = json.dumps(dict(verdict=verdict, defects=defects, evidence="Test"))
        return SimpleNamespace(status_code=200, json=lambda: {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}],
            "status": "completed", "model": MODEL, "usage": {"input_tokens": 900, "output_tokens": 100}})
    with State(tmp_path) as state:
        critic = NativeCritic(state, "job", MAX_USD_MICRO, post=post, key_path=key_file(tmp_path))
        result = critic.listen("1", excerpt)
        assert result["accepted"] is accept
        assert critic.listen("1", excerpt) == result
        assert calls == [RESPONSES]
        assert state.spent("job", "USD") == 11200
    assert b"fake-local-key" not in (tmp_path / "state.sqlite3").read_bytes()


def test_timeout_keeps_full_reservation_no_retry(tmp_path, excerpt):
    calls = []
    def post(url, **kwargs):
        calls.append(url)
        raise requests.Timeout()
    key = key_file(tmp_path)
    for _ in range(2):
        with State(tmp_path) as state:
            critic = NativeCritic(state, "job", RESERVE_USD_MICRO, key_path=key, post=post)
            assert not critic.listen("1", excerpt)["accepted"]
            assert state.spent("job", "USD") == RESERVE_USD_MICRO
            assert critic.listen("2", Pair(excerpt.b, excerpt.a, {}))["status"] == "budget_exhausted"
            with pytest.raises(ValueError):
                NativeCritic(state, "job", MAX_USD_MICRO+1)
    assert calls == [RESPONSES]


def test_unknown_reservations_and_concurrent_claims(tmp_path):
    with State(tmp_path) as state:
        assert state.reserve("job", "USD", "lost", 10, 50) is None
    def claim(i):
        with State(tmp_path) as state:
            try:
                state.reserve("job", "USD", str(i), 20, 50)
                return 1
            except BudgetExceeded:
                return 0
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(claim, range(12))) == 2
    with State(tmp_path) as state:
        assert state.spent("job", "USD") == 50
        assert state.reserve("job", "USD", "lost", 10, 50)["status"] == "unknown_after_interruption"


def test_metered_usage_cannot_reopen_the_hard_spend_limit(tmp_path, excerpt):
    with State(tmp_path) as state:
        state.reserve("job", "USD", "first", RESERVE_USD_MICRO, RESERVE_USD_MICRO)
        state.settle("job", "USD", "first", 6000, {"status": "native", "accepted": True})
        assert state.spent("job", "USD") == 6000
        assert state.exposure("job", "USD") == RESERVE_USD_MICRO
        critic = NativeCritic(state, "job", RESERVE_USD_MICRO + 6000, key_path=key_file(tmp_path),
                              post=lambda *a, **kw: pytest.fail("would oversubscribe"))
        assert critic.listen("2", excerpt)["status"] == "budget_exhausted"
        oversized = Pair(excerpt.a + bytes(3_000_000), excerpt.b, {})
        assert critic.listen("3", oversized)["status"] == "configuration_or_audio_error"
        assert state.exposure("job", "USD") == RESERVE_USD_MICRO


def test_recover_after_rename_and_repair_corrupt_artifact(tmp_path, monkeypatch):
    calls = []
    def work(out):
        calls.append(1)
        (out / "audio").write_bytes(b"master")
        return {"accepted": True}
    with State(tmp_path) as state, state.run({"album": "x"}) as job:
        args = (job, STAGES[2], "1", {"recipe": "v4"}, work)
        with monkeypatch.context() as m:
            def crash(*args):
                raise InterruptedError()
            m.setattr(state, "_complete", crash)
            with pytest.raises(InterruptedError):
                state.step(*args)
        item = state.step(*args)
        assert len(calls) == 1
        (item.path / "audio").write_bytes(b"tampered")
        assert (state.step(*args).path / "audio").read_bytes() == b"master"
        assert len(calls) == 2
        with pytest.raises(RuntimeError, match="already running"), exclusive(tmp_path / f"{job}.lock"):
            pytest.fail("parallel lease")


def test_no_shell_expansion(tmp_path):
    key = key_file(tmp_path)
    key.write_text("OPENAI_API_KEY=$(touch unexpected)")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        api_key(key)


def test_model_canon():
    """Ban retired model IDs throughout tracked code/config, including hidden dotfiles."""
    root = Path(__file__).resolve().parents[1]
    banned = re.compile(r"(?:gpt-6[.]2-astra|gemini-4-arg[o]n|claude-sonne[t])", re.I)
    found = []
    for folder, dirs, files in os.walk(root):
        ignore = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache"}
        if Path(folder) == root:
            ignore.add("out")
        if Path(folder) == root / "data":
            ignore.add("declipping")
        dirs[:] = sorted(set(dirs) - ignore)
        for name in files:
            path = Path(folder, name)
            if path.is_symlink() or path.suffix.lower() in {
                    ".pdf", ".jpg", ".png", ".flac", ".wav", ".mp3", ".pyc"}:
                continue
            if banned.search(path.read_text(errors="replace")):
                found.append(path.relative_to(root))
    assert not found
    assert MODEL == "gpt-6.3-astra"


def test_commit_marker_before_rename_recovered_and_input_identity_pinned(tmp_path, monkeypatch):
    calls = []
    def work(folder):
        calls.append("done")
        (folder / "artifact").write_text("verified")
        return {"value": 7}
    with State(tmp_path) as state, state.run({"name": "album"}) as job:
        args = (job, STAGES[2], "001", {"input": "pinned"}, work)
        state.pin(job, "tracks", ["abc", "def"])
        with monkeypatch.context() as m:
            def reboot(path, target):
                raise InterruptedError
            m.setattr(Path, "rename", reboot)
            with pytest.raises(InterruptedError):
                state.step(*args)
    with State(tmp_path) as state, state.run({"name": "album"}) as job:
        state.pin(job, "tracks", ["abc", "def"])
        with pytest.raises(ValueError, match="tracks changed"):
            state.pin(job, "tracks", ["def", "abc"])
        item = state.step(*args)
        assert (item.path / "artifact").read_text() == "verified" and item.data == {"value": 7}
        assert calls == ["done"]
        assert not list(tmp_path.rglob("*.part"))


def test_torn_marker_regenerates_only_the_damaged_step(tmp_path):
    calls = []
    def work(folder):
        calls.append(1)
        return {}
    with State(tmp_path) as state, state.run({"name": "sample"}) as job:
        good = (job, STAGES[0], "A", {}, work)
        bad = (job, STAGES[0], "B", {}, work)
        state.step(*good)
        (state.step(*bad).path.parent / "commit.json").write_bytes(b"\xff{")
        state.step(*good)
        state.step(*bad)
        assert len(calls) == 3


def test_credit_exhaustion_persists_and_skips_remaining_audio(tmp_path, excerpt):
    key = key_file(tmp_path)
    calls = []
    def refused(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=429, json=lambda: {"error": {
            "type": "insufficient_quota", "code": "credit_balance_exhausted",
            "message": "private data must be discarded"}})
    with State(tmp_path) as state:
        critic = NativeCritic(state, "job", MAX_USD_MICRO, post=refused, key_path=key)
        verdict = critic.listen("001", excerpt)
        assert not verdict["accepted"] and verdict["status"] == "http_429"
        assert "private" not in json.dumps(verdict)
    key.unlink()
    with State(tmp_path) as state:
        critic = NativeCritic(state, "job", MAX_USD_MICRO, post=refused, key_path=key)
        assert critic.listen("001", excerpt) == verdict
        new = critic.listen("002", Pair(excerpt.b, excerpt.a, {}))
        assert not new["accepted"] and new["status"] == "provider_unavailable"
        assert state.spent("job", "USD") == RESERVE_USD_MICRO and calls == [RESPONSES]

    def funded(url, **kwargs):
        calls.append(url)
        answer = json.dumps({"verdict": "pass", "defects": [], "evidence": "No added ringing"})
        return SimpleNamespace(status_code=200, json=lambda: {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}],
            "status": "completed", "model": MODEL, "usage": {"input_tokens": 852, "output_tokens": 79}})

    with State(tmp_path) as state:
        resumed = NativeCritic(state, "job", MAX_USD_MICRO, post=funded,
                               key_path=key_file(tmp_path), retry_failed=True)
        passed = resumed.listen("001", excerpt)
        assert passed["accepted"] and passed["request_sha256"] == verdict["request_sha256"]
        restarted = NativeCritic(state, "job", MAX_USD_MICRO, post=funded, key_path=key)
        assert restarted.listen("001", excerpt) == passed
        assert restarted.listen("002", Pair(excerpt.b, excerpt.a, {}))["accepted"]
        assert state.exposure("job", "USD") == 3 * RESERVE_USD_MICRO
        assert calls == [RESPONSES] * 3


def test_plain_429_retry_once_per_resume_cannot_recycle_budget(tmp_path, excerpt):
    calls = []

    def refused(url, **kwargs):
        calls.append(url)
        return SimpleNamespace(status_code=429, json=lambda: {})

    with State(tmp_path) as state:
        for expected in ("http_429", "http_429", "budget_exhausted"):
            critic = NativeCritic(state, "job", 2 * RESERVE_USD_MICRO, post=refused,
                                  key_path=key_file(tmp_path), retry_failed=True)
            for _ in range(2):
                result = critic.listen("001", excerpt)
                assert not result["accepted"] and result["status"] == expected
        assert state.exposure("job", "USD") == 2 * RESERVE_USD_MICRO
        assert calls == [RESPONSES] * 2


def test_interrupted_retry_never_replays_on_resume(tmp_path, excerpt):
    responses = iter([SimpleNamespace(status_code=429, json=lambda: {}), None])

    def post(url, **kwargs):
        response = next(responses)
        if response is None:
            raise KeyboardInterrupt
        return response

    with State(tmp_path) as state:
        def resume():
            return NativeCritic(state, "job", MAX_USD_MICRO, post=post,
                                key_path=key_file(tmp_path), retry_failed=True).listen("1", excerpt)

        assert resume()["status"] == "http_429"
        with pytest.raises(KeyboardInterrupt):
            resume()
        assert resume() == {"accepted": False, "status": "unknown_after_interruption"}
        assert state.exposure("job", "USD") == 2 * RESERVE_USD_MICRO
