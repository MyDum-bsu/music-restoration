"""Clean invariance and sign-consistent reconstruction at native rates."""
import numpy as np
import pytest

from research.corpus_synth import _clean_music_signal
from rnext.dsp.clip_detector import detect_hard_clip_v2
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.mastering import _Transform, detect_supported_clip, multiscale_declip, propose, restore
from rnext.dsp.neural import self_supervised
from rnext.dsp.stereo_safety import stereo_lr_correlation


@pytest.mark.parametrize("seed", range(10))
def test_ten_clean_masters_bit_exact(seed):
    sr = (8000, 16000, 22050, 44100, 48000)[seed % 5]
    x = _clean_music_signal(500+seed, sr, 1.25, percussive=seed % 2 == 0)
    bits = 16 if seed < 5 else 24
    x = np.rint(x * .55 * (1 << (bits-1))) / (1 << (bits-1))
    if seed % 3 == 0:
        x = x[:, :1]
    if seed == 8:
        x[:, 1] = -x[:, 0]
    y, report = restore(x, sr, bits=bits)
    assert report["status"] == "kept_original"
    assert x.tobytes() == y.tobytes() and x.dtype == y.dtype
    assert not report["clip_diagnosis"]["masked_samples"]


def test_tight_frame_non_multiple_including_endpoints():
    x = np.random.default_rng(56).normal(size=14357).astype("f")
    t = _Transform(x, 4096)
    np.testing.assert_allclose(t.synthesize(t.analyze(x)), x, atol=1e-6, rtol=1e-6)


def test_hard_clip_and_phase_inverted():
    sr = 12000
    t = np.arange(sr) / sr
    wave = .74 * np.sin(2*np.pi*219*t) + .17*np.sin(2*np.pi*761*t)
    clean = np.stack([wave, -wave], axis=1)
    x = clean.clip(-.60, .60).astype("f")
    y, mask, report = propose(x, sr)
    assert report["status"] == "processed_candidate"
    assert (abs(y[mask]) >= abs(x[mask])).all()
    np.testing.assert_array_equal(y[~mask], x[~mask])
    assert np.mean((y-clean)**2) < .3*np.mean((x-clean)**2)
    assert stereo_lr_correlation(y) == pytest.approx(-1., abs=1e-6)
    z, _ = restore(x, sr)
    assert true_peak_dbfs(z, sr) <= -1


def test_mask_crossing_two_chunk_seams_and_silent_channel():
    sr = 8000
    clean = np.zeros((27000, 2))
    clean[:, 0] = .7*np.sin(np.arange(len(clean)) * (2*np.pi*341/sr))
    x = clean.clip(-.54, .54)
    mask = x != clean
    y, meta = multiscale_declip(x, sr, mask, iterations=72, block_seconds=.25)
    assert meta["solved_blocks"] > 1
    assert np.max(abs(np.diff(y[:, 0]))) < .3
    np.testing.assert_array_equal(x[~mask], y[~mask])
    assert np.mean((y-clean)**2) < np.mean((x-clean)**2)
    with pytest.raises(ValueError):
        multiscale_declip(x, sr, mask, iterations=-1)


def test_silence_and_dc_offset_are_not_declip_targets():
    for level in (0., .02):
        x = np.full((16000, 1), level)
        y, report = restore(x, 16000)
        assert report["status"] == "kept_original"
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("sr", [12000, 44100, 48000])
@pytest.mark.parametrize("bits", [16, 24])
@pytest.mark.parametrize("period", [24, 96, 128])
def test_two_sample_crests_on_clean_sines_and_dither(sr, bits, period):
    signal = .55*np.cos(2*np.pi*(np.arange(sr) + .5)/period)
    scale = 2**(bits-1)
    rng = np.random.default_rng(4819)
    for dither in (0., rng.random(sr)-rng.random(sr)):
        x = (np.rint(signal*scale+dither)/scale).astype("f")[:, None]
        y, mask, report = propose(x, sr, bits=bits)
        assert not mask.any() and report["status"] == "kept_original"
        np.testing.assert_array_equal(y, x)
        z, info = self_supervised(x, sr, None, None, bits=bits)
        assert info["steps"] == 0
        np.testing.assert_array_equal(z, x)
        if np.isscalar(dither):
            assert report["clip_diagnosis"]["ambiguous_samples"] > 0
            degraded = np.rint(x.clip(-.4, .4)*scale)/scale
            pair = np.column_stack([x, degraded])
            raw, _ = detect_hard_clip_v2(pair, sr, bits=bits)
            detected, _ = detect_supported_clip(pair, sr, bits)
            assert raw[:, 0].any() and not detected[:, 0].any()
            assert detected[:, 1].any()
            np.testing.assert_array_equal(detected[:, 1], raw[:, 1])


@pytest.mark.parametrize("period", [20, 100, 162])
def test_square_wave_without_reliable_samples_is_not_a_repair_target(period):
    sr = 12000
    x = (.37*np.sign(np.cos(2*np.pi*(np.arange(sr)+.5)/period)))[:, None].astype("f")
    assert detect_hard_clip_v2(x, sr, bits=24)[0].all()
    y, mask, info = propose(x, sr)
    assert not mask.any() and info["status"] == "kept_original"
    np.testing.assert_array_equal(y, x)
