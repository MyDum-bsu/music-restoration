"""Clean invariance and sign-consistent reconstruction at native rates."""
import numpy as np
import pytest

from research.corpus_synth import _clean_music_signal
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.mastering import _Transform, multiscale_declip, propose, restore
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
