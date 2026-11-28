"""Offline v3 acceptance: measure the delivered waveform, not claimed deltas."""
import json
import shutil
import sys

import numpy as np
import pytest

from rnext import features as F
from rnext.dsp.album_profiler import profile_album, profile_track, spectrum_db
from rnext.dsp.cascade_v3 import Recipe, run_album
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.multiband_expand import expand, split_bands


SR = 24000
requires_flac = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ('ffmpeg', 'ffprobe', 'flac')),
    reason='FLAC delivery integration requires ffmpeg, ffprobe and flac',
)


def metal_mix():
    t = np.arange(SR * 9) / SR
    age = t % .25
    note = np.where(t % 1 < .5, 98., 110.)
    phase = 2 * np.pi * np.cumsum(note) / SR
    guitar = .38 * np.tanh(2 * (np.sin(phase) + .55 * np.sin(1.5 * phase + .2)))
    bass = .22 * np.sin(.5 * phase)
    noise = np.random.default_rng(2026).standard_normal(len(t))
    noise = np.convolve(noise, [.25, .5, .25], mode='same')
    drum = 1.7 * np.exp(-age / .028) * (np.sin(2 * np.pi * 65 * age) + .45 * noise)
    dry = guitar * (.5 + .5 * np.exp(-age / .12)) + bass + drum
    return (.87 * np.tanh(1.8 * dry))[:, None]


def test_crushed_metal_recovery():
    x = metal_mix()
    assert F.tt_dr(x, SR)[1] == pytest.approx(3.75, abs=.12)
    outputs, report = run_album({'metal': (x, SR)})
    y = outputs['metal']
    assert report['tracks']['metal']['mode'] == 'cascade_loudness_war'
    assert y.shape == x.shape and y.dtype == np.float64
    assert F.tt_dr(y, SR)[1] >= 9.5
    assert F.crest_db(y) >= 13
    assert true_peak_dbfs(y, SR) <= -1
    assert not np.any(np.abs(np.diff(y, axis=0)) > .95)
    assert np.max(np.abs(spectrum_db(y, SR) - spectrum_db(x, SR))) <= .8
    # Also check the repository's independent spectral meter on source-active
    # bands, removing only a constant gain (the common headroom attenuation).
    orig = np.asarray(F.band_rms_db(x, SR))
    change = (F.band_rms_db(y, SR) - orig)[orig > orig.max()-60]
    assert np.max(abs(change - change.mean())) <= .8


def test_clean_album_passes_unchanged():
    rng = np.random.default_rng(311)
    x = .02 * rng.standard_normal((SR * 6, 2))
    x[::SR] *= 12
    assert F.tt_dr(x, SR)[1] >= 11
    album = {'first': (x, SR), 'second': (x * .4, SR)}
    profile = profile_album(album, workers=2)
    assert profile == profile_album(album, workers=1)
    assert profile['classification'] == 'clean_passthrough'
    assert len(profile['tracks']['first']['spectrum_db']) == 30
    outputs, report = run_album(album)
    assert report['album_gain_db'] == 0
    for name, (source, _) in album.items():
        assert report['tracks'][name]['mode'] == 'clean_passthrough'
        np.testing.assert_array_equal(outputs[name], source)


def test_recipe_json_round_trip():
    recipe = Recipe(ceiling_dbtp=-2, track_overrides={'metal': {'strength': .7,
                                                               'declip_engine': 'sspew'}})
    restored = Recipe.from_json(recipe.to_json())
    assert restored == recipe
    assert restored.to_json() == recipe.to_json()


@pytest.mark.parametrize('engine,method', [('aspade_v2', 'aspade_mit'), ('sspew', 'ss_pew_mit')])
def test_sparse_clipped_peaks_get_only_local_repair(engine, method):
    sr = 16000
    x = .03 * np.random.default_rng(0).standard_normal((6*sr, 1))
    mask = np.arange(len(x)) % 8000 < 3
    x[mask] = .6
    ys, report = run_album({'damaged': (x, sr)}, Recipe(declip_engine=engine))
    row = report['tracks']['damaged']
    assert row['mode'] == report['classification'] == 'declip_preserve'
    assert row['repair']['method'] == method
    assert row['profile']['plateau_density'] == pytest.approx(mask.mean())
    assert row['profile']['brickwall_density'] >= mask.mean()
    assert report['album_gain_db'] == 0
    assert np.any(ys['damaged'][mask] > x[mask])
    np.testing.assert_array_equal(ys['damaged'][~mask], x[~mask])


def test_complementary_bands_and_sustained_vocal_no_pumping():
    t = np.arange(3*SR)/SR
    # AM in an isolated vocal band isn't a percussive attack. Opposite channel
    # polarity must neither cancel the detector nor shift the stereo image.
    voice = .22*(1+.5*np.sin(2*np.pi*4*t))*np.sin(2*np.pi*960*t)
    x = np.column_stack([voice, -voice])
    bands = list(split_bands(x, SR))
    assert len(bands) == 4
    np.testing.assert_allclose(sum(bands), x, rtol=0, atol=1e-14)
    y = expand(x, x, SR)
    np.testing.assert_allclose(y[:, 1], -y[:, 0], atol=1e-14)
    np.testing.assert_allclose(y[SR:-SR], x[SR:-SR], rtol=0, atol=5e-5)


def test_lufs_calibration_and_gentle_route():
    t = np.arange(SR) / SR
    tone = (.1*np.sin(2*np.pi*1000*t))[:, None]
    assert profile_track(tone, SR)['lufs_i'] == pytest.approx(-23.0, abs=.1)
    assert profile_track(tone.repeat(2, axis=1), SR)['lufs_i'] == pytest.approx(-20., abs=.1)
    assert profile_track(tone * 0, SR)['lufs_i'] is None
    rng = np.random.default_rng(34)
    x = .18 * rng.standard_normal((SR*6, 1))
    assert profile_track(x, SR)['classification'] == 'gentle_dynamics'


@pytest.mark.parametrize('invalid', [{'strength': float('nan')}, {'mode': 'typo'},
                                     {'track_overrides': {'side': {'ceiling_dbtp': -3}}}])
def test_invalid_recipes_fail_closed(invalid):
    with pytest.raises(ValueError):
        Recipe.from_json(json.dumps(invalid))


@requires_flac
def test_cli_mixed_rate_album_headroom_and_override(tmp_path, monkeypatch):
    from scripts import restore_safe as cli
    from scripts.restore_per_track import write_24

    src, out = tmp_path/'src', tmp_path/'out'
    src.mkdir()
    write_24(metal_mix(), SR, src/'01.flac', 1)
    voice = (.08*np.sin(2*np.pi*200*np.arange(SR)/(SR//2)))[:, None]
    write_24(voice, SR//2, src/'02.flac', 2)
    recipe = Recipe(ceiling_dbtp=-2., track_overrides={'02.flac': {'mode': 'clean_passthrough'}})
    path = tmp_path/'custom.json'
    path.write_text(recipe.to_json())
    monkeypatch.setattr(sys, 'argv', ['restore_safe', '--src', str(src), '--out', str(out),
                                      '--workers', '2', '--cascade-v3', '--recipe', str(path)])
    assert cli.main() == 0
    a, b = json.loads((out/'report.json').read_text())
    assert Recipe.from_json((out/'recipe.json').read_text()) == recipe
    assert a['delivery_qc']['tp_dbfs'] <= -2.
    assert a['delivery_qc']['dr'] >= 9.5 and a['delivery_qc']['spikes'] == 0
    assert b['mode'] == 'clean_passthrough' != b['profile']['classification']
    assert a['album_headroom'] == b['album_headroom']
    gain = b['album_headroom']['album_gain_db']
    assert gain < 0
    orig, rate = F.decode_f32(src/'02.flac', channels=None, strict=True)
    delivered, out_rate = F.decode_f32(out/'02.flac', channels=None, strict=True)
    assert rate == out_rate == SR//2
    np.testing.assert_allclose(delivered, orig.astype(np.float64)*10**(gain/20), atol=2./8388608, rtol=0)


@requires_flac
def test_rejected_encode_publishes_no_album(tmp_path, monkeypatch):
    from scripts import restore_safe as cli
    from scripts.restore_per_track import write_24

    src, out = tmp_path/'track.flac', tmp_path/'out'
    write_24(metal_mix(), SR, src, 1)
    encode = cli._encode_to
    monkeypatch.setattr(cli, '_encode_to', lambda y, sr, staged: encode(y*.99, sr, staged))
    with pytest.raises(ValueError, match='encoded waveform differs'):
        cli.restore_album(src, out, cascade_v3=True, workers=1)
    assert not list(out.iterdir())
