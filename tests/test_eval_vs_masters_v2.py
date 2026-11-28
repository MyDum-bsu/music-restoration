"""Offline arena and blind-pack regressions."""
import csv
import json
import wave

import numpy as np
import pytest

from scipy.io import wavfile
from scripts import abx_pack, eval_vs_masters as arena


MASTERS = ('alias_divas', 'lichnoy_yozhyg')
CANDIDATES = ('ours_cpu_v3', 'ours_gpu_stem')
SIDES = (*MASTERS, *CANDIDATES)


@pytest.fixture(autouse=True)
def no_external_tools(monkeypatch, tmp_path):
    # Exercise the production PCM path even on machines with ffmpeg installed.
    monkeypatch.setenv('PATH', str(tmp_path / 'empty-bin'))


def manifest(root, baseline=False):
    release = {'release': 'fixture', 'masters': {s: s for s in MASTERS},
               'candidates': {s: s for s in CANDIDATES}}
    if baseline:
        release['orig'] = 'orig'
    path = root / 'manifest.json'
    path.write_text(json.dumps({'releases': [release]}))
    return path


def tone(path, seconds, hz, gain, phase, rate=12000, quiet_until=0):
    path.parent.mkdir(exist_ok=True)
    t = np.arange(seconds * rate) / rate
    angle = 2 * np.pi * hz * t
    lr = np.column_stack([np.sin(angle), np.sin(angle + phase)])
    lr *= (gain * np.where(t < quiet_until, 0.1, 1.0))[:, None]
    with wave.open(str(path), 'wb') as f:
        f.setparams((2, 2, rate, 0, 'NONE', 'not compressed'))
        f.writeframes(np.round(32767 * lr).astype('<i2').tobytes())


def test_unsigned_mono_wav_is_centered_before_downmix(tmp_path):
    path = tmp_path / 'mono.wav'
    wavfile.write(path, 8000, np.array([0, 128, 192, 255], dtype=np.uint8))
    native, rate = arena.decode_pcm(path)
    assert rate == 8000
    np.testing.assert_array_equal(native[:, 0], [-1.0, 0.0, 0.5, 127/128])
    stereo, _ = arena.decode_pcm(path, 1/rate, 2/rate, stereo=True)
    np.testing.assert_allclose(stereo, [[0, 0], [0.5**1.5, 0.5**1.5]])


def test_overall_verdict_reads_summary_cells():
    cells = {metric: {"verdict": "better", "abs_ours": 0.1, "abs_orig": 1.0}
             for metric in arena.METRICS}
    cells["lufs"]["verdict"] = "comparable"
    assert arena.overall_verdict(cells) == "better"  # six better, none worse


@pytest.mark.parametrize('baseline', [False, True])
def test_two_masters_two_candidates(tmp_path, baseline):
    aliases = (*SIDES, 'orig') if baseline else SIDES
    for n in (1, 2):
        for i, side in enumerate(aliases):
            # Masters exchange levels: a distance of means would be zero.
            gain = (0.125, 0.5)[(n + i) % 2]
            tone(tmp_path / side / f'{n:02} {side}.wav', 4, 1000, gain,
                 np.pi/2 if i == 1 else 0)
    tone(tmp_path / SIDES[0] / '03 unmatched.wav', 4, 250, .7, 0)
    out, report = tmp_path / 'out', tmp_path / 'report.md'
    assert arena.main(['--manifest', str(manifest(tmp_path, baseline)), '--out-dir', str(out),
                       '--report', str(report)]) == 0
    release, = json.loads((out / 'summary.json').read_text())['releases']
    assert release['masters'] == list(MASTERS) and release['candidates'] == list(CANDIDATES)
    assert release['tracks'] == 2 and release['skipped'][0]['track'] == '03 unmatched'
    matrix = release['pairwise_distance_matrix']
    assert set(matrix) == set(aliases)
    for a in aliases:
        assert set(matrix[a]) == set(aliases)
        assert set(matrix[a][a].values()) == {0}
        for b in aliases:
            assert matrix[a][b] == matrix[b][a]
            assert min(matrix[a][b].values()) >= 0
    inter = matrix[MASTERS[0]][MASTERS[1]]
    assert release['inter_master_spread'] == inter
    assert inter['true_peak_db'] == pytest.approx(12, abs=.15)
    assert inter['ipd_abs_deg'] == pytest.approx(90, abs=.1)
    assert matrix[SIDES[0]][SIDES[2]]['band_rms_db'] == 0
    if baseline:
        assert set(release['comparisons'][CANDIDATES[0]]) == set(MASTERS)
    else:
        assert 'comparisons' not in release
    with (out / 'tracks.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(aliases) * 2
    assert set(r['side'] for r in rows) == set(aliases)
    assert all(name in report.read_text() for name in aliases)
    assert {'dr14', 'crest_db', 'true_peak_db', 'clip_samples', 'spikes_over_09',
            'sample_jumps_gt095', 'band_tilt_db_oct', 'side_mid_db',
            'ipd_abs_deg', 'transient_punch_db'} <= rows[0].keys()
    assert float(rows[0]['transient_punch_db']) == pytest.approx(3, abs=.1)


def test_spectrum_waveform_overlays(tmp_path, monkeypatch):
    from scripts import spectrum_report as spectrum

    for i, side in enumerate(SIDES):
        tone(tmp_path / side / '01 title.wav', 2, 200 + 90*i, .25, 0, rate=12000 + 4000*i)
    original_page = spectrum.fig_page

    def check_page(*args):
        fig = original_page(*args)
        for ax in (fig.axes[0], fig.axes[3]):  # waveform and band spectrum
            assert set(ax.get_legend_handles_labels()[1]) == {'original', 'restored', *MASTERS}
        return fig

    monkeypatch.setattr(spectrum, 'fig_page', check_page)
    args = ['--orig', str(tmp_path / SIDES[2]), '--restored', str(tmp_path / SIDES[3]),
            '--out', str(tmp_path / 'plots')]
    for ref in MASTERS:
        args.extend(['--master', f'{ref}={tmp_path/ref}'])
    assert spectrum.main(args) == 0
    assert (tmp_path / 'plots/1_title.png').is_file()


def steady_tone_lufs(pcm, hz):
    """Independent BS.1770 oracle for steady 48 kHz stereo tones. Every block
    passes the gate, so multiply measured channel power by the two published
    K-filter power responses at the tone frequency (ITU-R BS.1770, Annex 1).
    """
    z = np.exp(-2j * np.pi * hz / 48000)
    shelf = (1.53512485958697 - 2.69169618940638*z + 1.19839281085285*z*z) / (
        1 - 1.69065929318241*z + 0.73248077421585*z*z)
    highpass = (1 - 2*z + z*z) / (1 - 1.99004745483398*z + 0.99007225036621*z*z)
    power = np.mean(np.square(pcm), axis=0).sum()
    return -0.691 + 10 * np.log10(power * abs(shelf * highpass)**2)


def test_blind_pack_measured_on_exported_audio(tmp_path):
    frequencies = dict(zip(SIDES, (100, 500, 2000, 3500)))
    for i, side in enumerate(SIDES):
        first = tmp_path / side / f'01 {side}.wav'
        tone(first, 34, frequencies[side], (.8, .25, .08, .02)[i], 0, quiet_until=4)
        # Track selection needs five numbered inputs, but the tone oracle only
        # needs one recording per side. Don't store five identical PCM copies.
        for n in range(2, 6):
            (first.parent / f'{n:02} {side}.wav').hardlink_to(first)
    out = tmp_path / 'listening'
    assert abx_pack.main(['--manifest', str(manifest(tmp_path)), '--out', str(out),
                          '--seed', '23', '--target-lufs', '0']) == 0
    key = json.loads((out / 'answer_key.json').read_text())
    public = (out / 'pack.json').read_text()
    assert not any(s in public for s in SIDES)
    items = json.loads(public)['items']
    assert [key[it['id']]['track'] for it in items] == [1, 3, 5]
    assert len({tuple(entry['labels'].values()) for entry in key.values()}) > 1
    targets = {it['matched_lufs'] for it in items}
    assert len(targets) == 1 and targets.pop() < 0  # common feasible target, not four peak clamps
    for item in items:
        answer = key[item['id']]
        assert answer['start_s'] == 4
        assert set(answer['labels'].values()) == set(SIDES)
        assert set(item['files']) == set(answer['labels']) == set('ABCD')
        measured = []
        for label, rel in item['files'].items():
            assert not any(s in rel for s in SIDES)
            path = out / rel
            with wave.open(str(path), 'rb') as f:
                assert (f.getnframes(), f.getframerate(), f.getnchannels(), f.getsampwidth()) == (
                    30 * 48000, 48000, 2, 3)
            sr, samples = wavfile.read(path)
            pcm = samples.astype(np.float64) / 2**31  # left-justified PCM24
            dominant_hz = np.abs(np.fft.rfft(pcm[:sr, 0])).argmax()
            hz = frequencies[answer['labels'][label]]
            assert dominant_hz == pytest.approx(hz, abs=1)
            measured.append(steady_tone_lufs(pcm, hz))
        assert max(measured) - min(measured) <= .15
        assert max(abs(i - item['matched_lufs']) for i in measured) <= .1 + 1e-9
