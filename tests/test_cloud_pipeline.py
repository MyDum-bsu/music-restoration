"""Offline cloud-worker regressions; no Drive credentials or torrent peers."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock
import wave

import numpy as np

import pytest

from rnext.cloud import drive, torrent_intake
from scripts import cloud_restore_album as pipeline


def test_album_drive_plan_uses_intake_and_dated_runs(tmp_path, monkeypatch):
    monkeypatch.delenv('MR_RCLONE_REMOTE', raising=False)
    dest = tmp_path / 'download'
    pull = drive.pull_album('Moon Disc', dest)
    assert not pull.executed and not dest.exists()
    assert pull.remote_uri == drive.DEFAULT_REMOTE_BASE + '/intake/Moon Disc'
    run = tmp_path / '2026-11-28_Moon Disc'
    run.mkdir()
    (run / 'REPORT.md').write_text('# Moon Disc')
    push = drive.push_album(run)
    assert not push.executed
    assert push.remote_uri == drive.DEFAULT_REMOTE_BASE + '/runs/' + run.name
    assert push.commands[-1][1:3] == ['check', '--one-way']


class FakeDrive:
    """Model only the rclone operations this pipeline may issue; check actual bytes."""
    base = 'gdrive:offline/music-restoration'

    def __init__(self, root):
        self.root = root
        self.calls = []

    def path(self, arg):
        if arg.startswith(self.base + '/'):
            return self.root / arg[len(self.base) + 1:]
        return Path(arg)

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        dst = self.path(cmd[-1])
        if cmd[1] == 'lsjson':
            assert '--stat' in cmd
            return SimpleNamespace(returncode=0 if dst.exists() else 3)
        src = self.path(cmd[-2])
        if cmd[1] == 'copy':
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return SimpleNamespace(returncode=0)
        assert cmd[1:3] == ['check', '--one-way']
        files = [p.relative_to(src) for p in src.rglob('*') if p.is_file()]
        assert files and all((src / p).read_bytes() == (dst / p).read_bytes() for p in files)
        return SimpleNamespace(returncode=0, stderr=f'{len(files)} matching files')


@pytest.fixture
def remote(tmp_path, monkeypatch):
    class Clock:
        @staticmethod
        def now(tz):
            assert tz is timezone.utc
            return datetime(2026, 11, 28, tzinfo=tz)

    monkeypatch.setattr(pipeline, 'datetime', Clock)
    bin_path = tmp_path / 'rclone'
    bin_path.touch()
    monkeypatch.setenv('MR_RCLONE_BIN', str(bin_path))
    monkeypatch.setenv('MR_WORK_DIR', str(tmp_path / 'work'))
    monkeypatch.setenv('MR_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('MR_RCLONE_REMOTE', FakeDrive.base)
    return FakeDrive(tmp_path / 'remote')


MAGNET = 'magnet:?xt=urn:btih:' + 'a' * 40 + '&dn=Moon+Disc'


@pytest.mark.parametrize('magnet', [False, True])
def test_aria2_runs_once_with_literal_source(tmp_path, monkeypatch, magnet):
    monkeypatch.setattr(shutil, 'which', lambda name: '/bin/' + name)
    torrent = tmp_path / 'a b;test.torrent'
    torrent.touch()
    source = MAGNET if magnet else str(torrent)
    calls = []

    def runner(cmd, **kwargs):
        calls.append(cmd)
        assert kwargs['timeout'] == 10 and not kwargs.get('shell')
        return SimpleNamespace(returncode=0)

    dest = tmp_path / 'intake'
    torrent_intake.download_torrent(source, dest, runner=runner, timeout=10)
    cmd, = calls
    assert cmd[0] == '/bin/aria2c' and cmd[-1] == source
    assert cmd[cmd.index('--dir') + 1] == str(dest)
    assert '--seed-time=0' in cmd


@pytest.mark.parametrize('completed', [True, False])
def test_transmission_fallback_waits_for_completion(tmp_path, monkeypatch, completed):
    # Mock discovery and the child, not PATH: writable test storage may be noexec.
    monkeypatch.setattr(shutil, 'which', {'transmission-cli': 'transmission-cli'}.get)
    launch = MagicMock()
    monkeypatch.setattr(subprocess, 'Popen', launch)
    proc = launch.return_value.__enter__.return_value
    proc.poll.return_value = None if completed else 0
    dest = tmp_path / 'incoming'

    def wait_results():
        cmd, = launch.call_args.args
        assert cmd[0] == 'transmission-cli' and cmd[-1] == MAGNET
        assert cmd[cmd.index('-w') + 1] == str(dest)
        config = Path(cmd[cmd.index('-g') + 1])
        hook = Path(cmd[cmd.index('-f') + 1])
        assert hook.is_file() and hook.parent == config
        if completed:
            proc.terminate.assert_not_called()
            (config / 'complete').touch()  # completion hook ran; client still seeds
            yield subprocess.TimeoutExpired(cmd, 1)
            proc.terminate.assert_called_once_with()
        yield 0  # child has exited

    proc.wait.side_effect = wait_results()
    if completed:
        torrent_intake.download_torrent(MAGNET, dest, timeout=5)
        proc.terminate.assert_called_once_with()
    else:  # a successful exit is not proof of a full download
        with pytest.raises(torrent_intake.IntakeError, match='before completion'):
            torrent_intake.download_torrent(MAGNET, dest, timeout=5)
        proc.terminate.assert_not_called()
    launch.assert_called_once()
    assert proc.wait.call_count == (2 if completed else 1)


@pytest.mark.parametrize('source', ['', 'magnet:?dn=only', 'magnet:?xt=urn:btih:short',
                                    'absent.torrent', 'https://example.test/a'])
def test_invalid_torrent_source_never_executes(tmp_path, source):
    with pytest.raises(torrent_intake.IntakeError):
        torrent_intake.download_torrent(source, tmp_path, runner=pytest.fail)


def test_torrent_errors_do_not_log_uri_or_try_another_client(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda name: name)
    calls = []

    def timeout(cmd, **kwargs):
        calls.append(cmd)
        raise subprocess.TimeoutExpired(cmd, kwargs['timeout'])

    with pytest.raises(torrent_intake.IntakeError, match='timed out') as error:
        torrent_intake.download_torrent(MAGNET, tmp_path, runner=timeout)
    assert len(calls) == 1 and MAGNET not in str(error.value)


def test_download_failure_does_not_stage_partial_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, 'which', lambda name: name)

    def failed(source, dest):
        (dest / '01.flac').touch()
        torrent_intake.download_torrent(source, dest / 'sub', runner=lambda *a, **kw: SimpleNamespace(returncode=9))

    run = tmp_path / 'run'
    with pytest.raises(torrent_intake.IntakeError, match='exit 9'):
        torrent_intake.intake_album(MAGNET, run, kind='magnet', downloader=failed)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('kind', ['local', 'magnet', 'torrent'])
def test_worker_sources_route_to_same_run(tmp_path, remote, kind, monkeypatch):
    src = tmp_path / 'Moon Disc'
    src.mkdir()
    (src / '01.flac').write_bytes(b'original')
    (src / 'tracker.txt').write_text('not part of run')
    calls = []

    def download(value, dest):
        calls.append(value)
        shutil.copytree(src, dest / 'Wrapped album')

    def process(run, album, scratch):
        assert album == 'Moon Disc'
        assert (run / 'orig/01.flac').read_bytes() == b'original'
        (run / 'REPORT.md').write_text('# Done')

    monkeypatch.setattr(pipeline, 'process_album', process)
    source = {'local': str(src), 'magnet': MAGNET, 'torrent': str(src.with_suffix('.torrent'))}[kind]
    run = pipeline.run_pipeline(kind, source, runner=remote, downloader=download)
    assert run.name == '2026-11-28_Moon Disc'
    assert run.parent == tmp_path / 'work/runs'
    assert calls == ([] if kind == 'local' else [source])
    assert not list(run.rglob('tracker.txt'))
    assert [c[1] for c in remote.calls] == ['lsjson', 'copy', 'check']
    with pytest.raises(FileExistsError):
        pipeline.run_pipeline(kind, source, runner=remote, downloader=download)
    with pytest.raises(drive.DriveError, match='already exists'):
        drive.push_album(run, dry_run=False, runner=remote)
    assert [c[1] for c in remote.calls[3:]] == ['lsjson']


@pytest.mark.parametrize('bad', ['../other', 'intake/../other', 'gdrive:elsewhere/album', 'a/b', '.env', ''])
def test_drive_intake_bounded_to_one_album(tmp_path, remote, bad):
    with pytest.raises((ValueError, drive.DriveError)):
        pipeline.run_pipeline('gdrive', bad, runner=remote)
    assert not remote.calls


def test_empty_and_unsafe_album_never_publish(tmp_path, remote):
    src = tmp_path / 'empty'
    src.mkdir()
    with pytest.raises(torrent_intake.IntakeError, match='no FLAC or WAV'):
        pipeline.run_pipeline('local', str(src), runner=remote)
    (src / '01.flac').symlink_to(tmp_path / 'outside')
    with pytest.raises(torrent_intake.IntakeError, match='symlink'):
        pipeline.run_pipeline('local', str(src), album='links', runner=remote)
    assert not remote.calls


def test_drive_failures_are_not_published_or_reported_as_success(tmp_path, remote):
    (remote.root / 'intake/Empty').mkdir(parents=True)
    with pytest.raises(drive.DriveError, match='missing orig'):
        pipeline.run_pipeline('gdrive', 'Empty', runner=remote)
    assert len(remote.calls) == 1
    run = tmp_path / '2026-11-28_BadCheck'
    run.mkdir()
    (run / 'REPORT.md').touch()

    def corrupt(cmd, **kw):
        if cmd[1] == 'check':
            return SimpleNamespace(returncode=0, stderr='0 matching files')
        return remote(cmd, **kw)

    with pytest.raises(drive.DriveError, match='check --one-way failed'):
        drive.push_album(run, dry_run=False, runner=corrupt)


def test_incomplete_measurement_does_not_push(tmp_path, remote, monkeypatch):
    source = remote.root / 'intake/Album/orig'
    source.mkdir(parents=True)
    (source / '01.flac').touch()

    def failed(*args):
        raise ValueError('QC failure')

    monkeypatch.setattr(pipeline, 'process_album', failed)
    with pytest.raises(ValueError, match='QC failure'):
        pipeline.run_pipeline('gdrive', 'Album', runner=remote)
    assert [c[1] for c in remote.calls] == ['copy']
    assert not (remote.root / 'runs').exists()
    assert not list((tmp_path / 'work/runs').rglob('REPORT.md'))


def test_cli_requires_exactly_one_source():
    for argv in ([], ['--gdrive-in', 'name', '--magnet', MAGNET]):
        with pytest.raises(SystemExit) as e:
            pipeline.main(argv)
        assert e.value.code == 2


def tone(path, hz):
    path.parent.mkdir(parents=True)
    sr = 12000
    t = np.arange(4 * sr) / sr
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, sr, 0, 'NONE', 'not compressed'))
        f.writeframes(np.rint(1000 * np.sin(t * 2 * np.pi * hz)).astype('<i2').tobytes())


@pytest.mark.parametrize('codec', ['pcm_s16le', 'pcm_s24le', 'pcm_f32le'])
def test_wav_to_flac_codec_boundary(tmp_path, monkeypatch, codec):
    source, dest = tmp_path / '01 tone.wav', tmp_path / '01 tone.flac'
    run = MagicMock(return_value=SimpleNamespace(stdout=codec + '\n'))
    monkeypatch.setattr(subprocess, 'run', run)
    if codec == 'pcm_f32le':
        with pytest.raises(ValueError, match='expected PCM16/24 WAV'):
            pipeline.wav_to_flac(source, dest)
        run.assert_called_once()
    else:
        pipeline.wav_to_flac(source, dest)
        probe, encode = run.call_args_list
        assert probe.args[0][0] == 'ffprobe' and probe.args[0][-1] == str(source)
        assert encode.args[0][0] == 'ffmpeg' and encode.args[0][-3:] == ['-c:a', 'flac', str(dest)]
        assert encode.args[0][encode.args[0].index('-i') + 1] == str(source)
        assert probe.kwargs['check'] and encode.kwargs['check']


class PcmTestCodec:
    """Lossless in-process stand-in for the worker's FLAC I/O, not its DSP.

    Files at the FLAC boundary contain NumPy PCM arrays in this test. This
    makes the delivered bytes reopenable after the simulated Drive transfer
    without a host codec or a path-to-samples registry.
    """

    @staticmethod
    def encode(pcm, sr, dest, bits=24):
        scale = 2 ** (bits - 1)
        samples = np.rint(pcm * scale)
        assert samples.min() >= -scale and samples.max() < scale
        with Path(dest).open('wb') as stream:
            np.savez_compressed(stream, pcm=samples.astype(np.int32), sr=sr, bits=bits)

    def from_wav(self, src, dest):
        pcm, sr = pipeline.arena.decode_pcm(src)
        with wave.open(str(src), 'rb') as stream:
            self.encode(pcm, sr, dest, bits=8 * stream.getsampwidth())

    @staticmethod
    def probe(path):
        with np.load(path, allow_pickle=False) as data:
            sr = int(data['sr'])
            frames, channels = data['pcm'].shape
            return dict(sr=sr, ch=channels, dur=frames / sr, bps=int(data['bits']))

    @staticmethod
    def decode(path, start_s=None, dur_s=None, *, channels=2, strict=False):
        with np.load(path, allow_pickle=False) as data:
            sr = int(data['sr'])
            pcm = data['pcm'].astype(np.float32) / 2 ** (int(data['bits']) - 1)
        first = round((start_s or 0) * sr)
        pcm = pcm[first:None if dur_s is None else first + round(dur_s * sr)]
        if channels == 2 and pcm.shape[1] == 1:
            pcm = np.repeat(pcm * np.sqrt(.5), 2, axis=1)
        return pcm.astype(np.float32), sr


@pytest.fixture
def pcm_codec(tmp_path, monkeypatch):
    codec = PcmTestCodec()
    monkeypatch.setenv('PATH', str(tmp_path / 'no-external-tools'))
    monkeypatch.setattr(pipeline, 'wav_to_flac', codec.from_wav)
    monkeypatch.setattr(pipeline.restore_safe, '_encode_to', codec.encode)
    monkeypatch.setattr(pipeline.restore_safe.F, 'decode_f32', codec.decode)
    monkeypatch.setattr(pipeline.restore_safe.F, 'ffprobe_audio', codec.probe)
    return codec


@pytest.mark.parametrize('masters', [(), ('master A', 'master B')])
def test_real_audio_through_verified_push(tmp_path, remote, pcm_codec, monkeypatch, masters):
    src = remote.root / 'intake/Test Album'
    original = src / 'orig/01 tone.wav'
    tone(original, 440)
    for i, alias in enumerate(masters):
        tone(src / 'masters' / alias / '01 reference.wav', 300 + 200 * i)
    restore = pipeline.restore_safe.restore_album

    def observe(*args, **kwargs):
        assert kwargs == dict(cascade_v3=True, workers=8)
        return restore(*args, **kwargs)

    monkeypatch.setattr(pipeline.restore_safe, 'restore_album', observe)
    run = pipeline.run_pipeline('gdrive', remote.base + '/intake/Test Album/', runner=remote)
    assert [c[1] for c in remote.calls] == ['copy', 'lsjson', 'copy', 'check']
    uploaded = remote.root / 'runs' / run.name
    assert uploaded.joinpath('orig', original.name).read_bytes() == original.read_bytes()
    assert (uploaded / 'restored/01 tone.flac').is_file()
    delivered, rate = pcm_codec.decode(uploaded / 'restored/01 tone.flac', channels=None)
    assert rate == 12000 and delivered.shape == (4 * rate, 1) and np.any(delivered)
    profile = json.loads((uploaded / 'album_profile.json').read_text())
    assert set(profile['tracks']) == {original.name} and 'classification' in profile
    row, = json.loads((uploaded / 'restored/report.json').read_text())
    for field in ('source', 'output'):
        assert not Path(row[field]).is_absolute()
        assert hashlib.sha256((uploaded / row[field]).read_bytes()).hexdigest() == row[field + '_sha256']
    summary, = json.loads((uploaded / 'arena/summary.json').read_text())['releases']
    assert set(summary['masters']) == set(masters or ['source_baseline'])
    assert summary['tracks'] == 1
    assert (uploaded / 'spectra/1_tone.png').is_file()
    assert (uploaded / 'spectra/1_tone.gif').is_file()
    public = uploaded / 'abx'
    item, = json.loads((public / 'pack.json').read_text())['items']
    key = json.loads((uploaded / 'private/answer_key.json').read_text())[item['id']]
    assert set(key['labels'].values()) == {'orig', 'ours_cpu_v3', *masters}
    assert key['X'] in ('A', 'B')
    assert len({(public / f).stat().st_size for f in item['files'].values()}) == 1
    for f in item['files'].values():
        audio, sr = pipeline.arena.decode_pcm(public / f)
        assert sr == 48000 and audio.shape == (4 * sr, 2)
        assert pipeline.abx_pack.loudness(audio, f) == pytest.approx(item['matched_lufs'], abs=.05)
    assert (public / item['files']['X']).read_bytes() == (public / item['files'][key['X']]).read_bytes()
    assert not (public / 'answer_key.json').exists() and 'labels' not in item
    assert 'listening preference' in (uploaded / 'REPORT.md').read_text()


# ---------- MR-COLAB-01: colab CLI forwarding through the album pipeline ----------


def test_gpu_stem_colab_flags_require_gpu_stem(tmp_path, capsys):
    src = tmp_path / 'Album'
    src.mkdir()
    for extra in (['--min-cu', '10'], ['--declip-before-stems']):
        with pytest.raises(SystemExit) as error:
            pipeline.main(['--local-in', str(src), '--work-dir', str(tmp_path / 'w'), *extra])
        assert error.value.code == 2
        assert 'require --gpu-stem' in capsys.readouterr().err
    assert not (tmp_path / 'w').exists()


def test_run_pipeline_forwards_colab_options_to_process_album(tmp_path, remote, monkeypatch):
    src = tmp_path / 'Album'
    src.mkdir()
    (src / '01.flac').write_bytes(b'x')
    captured = []

    def process(run, album, scratch, **kwargs):
        captured.append(kwargs)
        (run / 'REPORT.md').write_text('# Done')

    monkeypatch.setattr(pipeline, 'process_album', process)
    pipeline.run_pipeline('local', str(src), runner=remote, gpu_stem='htdemucs_ft',
                          colab_auth='oauth2', colab_gpu='T4', min_cu=25., declip_before_stems=True)
    kwargs, = captured
    assert kwargs['gpu_stem'] == 'htdemucs_ft'
    assert kwargs['colab_auth'] == 'oauth2'
    assert kwargs['colab_gpu'] == 'T4'
    assert kwargs['min_cu'] == 25.
    assert kwargs['declip_before_stems'] is True

    # Defaults: auto auth resolution, L4 tier, no budget floor, no pre-stem declip.
    captured.clear()
    pipeline.run_pipeline('local', str(src), runner=remote, work_dir=tmp_path / 'w2',
                          album='Second', gpu_stem='bs_roformer')
    kwargs, = captured
    assert kwargs['colab_auth'] == 'auto'
    assert kwargs['colab_gpu'] == 'L4'
    assert kwargs['min_cu'] is None
    assert kwargs['declip_before_stems'] is False
