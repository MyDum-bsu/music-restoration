"""Offline acceptance for the preview search and the delivered artifact."""
from dataclasses import replace
import json
import shutil
import subprocess

import numpy as np
import pytest

from rnext import features as F
from rnext.dsp.cascade_v3 import Recipe
from scripts import agent_tune as tune


SAFE = tune.Metrics(dr_gain=0, crest_gain=0, anchor_db=0, phase_drift=0,
                    pumping_db=0, tp_dbfs=-1, spikes=0, clips=0)


def test_rank_refine_and_rollback():
    # Winner moves away from the best seed. One mutant has spectacular DR but
    # unstable phase on just ONE track; another is safe but scores worse.
    seeds = [Recipe(strength=s) for s in (.5, 1.)]

    def evaluate(r):
        gain = {0.5: 0., 1.: 1., 1.25: 2., 1.5: 30.}.get(r.strength, -1.)
        good = replace(SAFE, dr_gain=gain, crest_gain=gain)
        bad = replace(good, phase_drift=.9)
        return [good, bad if r.strength == 1.5 else good]

    def mutations(r, step):
        return [Recipe(strength=r.strength + .25), Recipe(strength=r.strength - .25)]

    winner, history = tune.search(seeds, evaluate, mutations, rounds=2, workers=2)
    assert [h['winner']['strength'] for h in history] == [1., 1.25, 1.25]
    assert history[1]['score'] > history[0]['score']
    assert history[2]['score'] == history[1]['score']
    assert winner.strength == 1.25


@pytest.mark.parametrize('fault', [dict(spikes=1), dict(clips=1), dict(anchor_db=.81),
                                   dict(pumping_db=10.), dict(phase_drift=.9),
                                   dict(tp_dbfs=-.5), dict(dr_gain=float('nan'))])
def test_no_eligible_seed_fails_closed(fault):
    with pytest.raises(ValueError, match='no safe'):
        tune.search([Recipe()], lambda r: [replace(SAFE, **fault)], lambda r, i: [],
                    rounds=1, workers=1)


def crushed_percussion():
    sr = 12000
    t = np.arange(6 * sr) / sr
    noise = np.random.default_rng(42).normal(size=len(t))
    beat = np.exp(-(t % .25) / .028) * (np.sin(2*np.pi*65*t) + .45*noise)
    base = .38*np.sin(2*np.pi*98*t) + .22*np.sin(2*np.pi*147*t)
    return (.83*np.tanh(2*(base + 1.5*beat)))[:, None], sr


def test_real_preview_refines_crushed_percussion():
    x, sr = crushed_percussion()
    profile = tune.profiler.profile_album({'drums': (x, sr)})
    seeds = tune.candidates(profile)
    assert profile['classification'] == 'cascade_loudness_war'
    winner, history = tune.search(seeds, lambda r: tune.preview(r, [('drums', x, sr, 24, 0)]),
                                  lambda r, i: tune.refine(r, i, seeds), rounds=2, workers=2)
    assert history[1]['score'] > history[0]['score'] > 0
    assert history[2]['score'] == history[1]['score']
    assert winner not in seeds
    assert any(t['score'] is None for t in history[2]['trials'])


def test_climax_covers_loud_section_and_short_track():
    x = np.zeros((4000 * 37, 2))
    x[4000 * 7:, 1] = -.4
    assert tune.climax_start(x, 4000) == 7 * 4000
    assert tune.climax_start(x[:4], 4000) == 0


def test_phase_and_pumping_proxies_measure_audio_not_metadata():
    sr = 8000
    tone = .1*np.sin(2*np.pi*200*np.arange(sr)/sr)
    x = np.column_stack((tone, tone))
    # Hold the cascade meters fixed to isolate the two tuner-only meters.
    qc = dict(dr=4, crest_db=7, tp_dbfs=-10, max_spectral_drift_db=0, spikes=0)
    stable = tune.measure(x, .5*x, sr, qc, qc)
    assert stable.safe(-1) and stable.pumping_db < 1e-8
    inverted = tune.measure(x, x * [1, -1], sr, qc, qc)
    assert inverted.phase_drift > 1 and not inverted.safe(-1)
    mod = np.tile(np.repeat([1, .25], sr//10), 5)
    pumping = tune.measure(x, x*mod[:, None], sr, qc, qc)
    assert pumping.pumping_db > 10 and not pumping.safe(-1)


def test_intake_fails_closed(tmp_path):
    with pytest.raises(ValueError, match='FLAC'):
        tune.tune_album(tmp_path, tmp_path/'result')
    (tmp_path/'02.wav').touch()
    with pytest.raises(ValueError, match='adapt WAV'):
        tune.tune_album(tmp_path, tmp_path/'result')
    assert not (tmp_path/'result').exists()


requires_codecs = pytest.mark.skipif(not all(shutil.which(t) for t in ('ffmpeg', 'ffprobe', 'flac')),
                                     reason='FLAC integration needs codec tools')


@requires_codecs
def test_full_render_uses_preview_winner(tmp_path):
    # A quiet lead-in makes the climax offset unambiguous.
    x, sr = crushed_percussion()
    x = np.concatenate([np.tile(x, (5, 1)) * .35, np.tile(x, (5, 1))])
    source, out = tmp_path/'01 drums.flac', tmp_path/'tuned'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(sr), '-ac', '1',
                    '-i', '-', '-sample_fmt', 's32', str(source)],
                   input=x.astype('<f4').tobytes(), check=True)
    tuned = tune.tune_album(source, out, rounds=1)
    assert isinstance(tuned, tuple) and len(tuned) == 2
    summary, recipe_path = tuned
    history = json.loads((out/'tuning.json').read_text())
    assert history['previews'] == [{'track': source.name, 'start_frame': 30*sr, 'frames': 30*sr}]
    assert history['rounds'][-1]['score'] > 0
    assert recipe_path == out/'best_recipe.json'
    assert json.loads(recipe_path.read_text()) == summary['recipe']
    assert Recipe.from_json((out/'restored/recipe.json').read_text()) == Recipe.from_json(recipe_path.read_text())
    y, rate = F.decode_f32(out/'restored'/source.name, strict=True, channels=None)
    assert rate == sr and y.shape == x.shape
    assert F.crest_db(y) > F.crest_db(x) + 2
    assert F.ffprobe_audio(out/'restored'/source.name)['bps'] == 24


@requires_codecs
def test_clean_short_album_delivery(tmp_path):
    src, out = tmp_path/'01 silence.flac', tmp_path/'tuned'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                    'anullsrc=r=8000:cl=mono', '-t', '0.125', '-sample_fmt', 's16',
                    str(src)], check=True)
    assert tune.main(['--src', str(src), '--out', str(out), '--workers', '2']) == 0
    assert Recipe.from_json((out/'best_recipe.json').read_text()).mode == 'clean_passthrough'
    delivered = out/'restored'/src.name
    assert F.ffprobe_audio(str(delivered))['bps'] == 24
    x, sr = F.decode_f32(delivered, channels=None, strict=True)
    assert x.shape == (1000, 1) and sr == 8000 and not x.any()
    assert json.loads((out/'restored/report.json').read_text())[0]['delivery_qc']['spikes'] == 0
    with pytest.raises(ValueError, match='empty'):
        tune.tune_album(src, out)


def test_tune_album_returns_tuning_summary_and_best_recipe_path(tmp_path, monkeypatch):
    source = tmp_path / '01 flaky.flac'
    source.write_bytes(b'not decoded by the mocked tuner')
    profile = {'classification': 'clean_passthrough', 'tracks': {source.name: {'dr': 14}}}
    recipe = Recipe(mode='clean_passthrough')
    history = [{'winner': json.loads(recipe.to_json()), 'score': 0., 'trials': []}]
    monkeypatch.setattr(tune, 'diagnose', lambda files: (profile, []))
    monkeypatch.setattr(tune, 'candidates', lambda p: [recipe])
    monkeypatch.setattr(tune, 'search', lambda *args, **kwargs: (recipe, history))

    def deliver(src, out, root, winning_recipe, winning_profile, workers):
        assert winning_recipe == recipe and winning_profile == profile
        (root / 'restored').mkdir()
        (root / 'best_recipe.json').write_text(winning_recipe.to_json() + '\n', encoding='utf-8')

    monkeypatch.setattr(tune, 'deliver', deliver)
    result = tune.tune_album(source, tmp_path / 'tuned', rounds=0, workers=1)
    assert isinstance(result, tuple) and len(result) == 2
    summary, recipe_path = result
    assert recipe_path == tmp_path / 'tuned/best_recipe.json'
    assert summary['profile'] == profile
    assert summary['rounds'] == history
    assert summary['previews'] == []
    assert summary['tracks'] == 1
    assert json.loads(recipe_path.read_text()) == summary['recipe']
    assert json.loads((tmp_path / 'tuned/tuning.json').read_text())['recipe'] == summary['recipe']
