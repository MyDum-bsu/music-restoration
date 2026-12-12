"""Portable Colab worker. Only the VM worker (not the orchestrator) needs torch.

The rendered entry point runs this same module on the VM. Album-capable jobs
carry the inputs and repository DSP modules in one pack; no repository checkout
or local machine paths are needed on Colab.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

STEM_TASKS = ('demucs', 'bs_roformer')
ALBUM_TASKS = (*STEM_TASKS, 'neural_declip', 'audiosr')
VALID_TASKS = ('gpu_smoke', 'neural_declip', *STEM_TASKS, 'audiosr')
STEMS = ('drums', 'vocals', 'bass', 'other')
PACK_NAME = 'mr_album.zip'
# colab upload/download use a single base64 JSON request, not streaming I/O.
TRANSFER_BYTES = 16 * 1024 * 1024

STEM_OPTION_DEFAULTS = {
    'declip_before_stems': False,
    'declip_engine': 'aspade_v2',
    'drums_punch_db': 2.0,
    'other_expand_strength': 0.35,
    'ceiling_dbtp': -1.0,
}
NEURAL_OPTION_DEFAULTS = {
    'iterations': 12,
    'clip_threshold': .985,
    'n_fft': 2048,
}
_AUDIOSR_BOOTSTRAP = '''"""Launch the AudioSR worker in an isolated Python 3.11 dependency environment."""
import shutil
import subprocess
import sys


def run_isolated_audiosr(program):
    if shutil.which('uv') is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'uv'], check=True)
    uv = shutil.which('uv')
    base = [uv] if uv else [sys.executable, '-m', 'uv']
    subprocess.run([*base, 'run', '--isolated', '--no-project', '--python', '3.11',
                    '--with', 'audiosr==0.0.7', '--with', 'torch==2.8.0',
                    '--with', 'torchaudio==2.8.0', '--with', 'torchvision==0.23.0',
                    'python', '-c', program], check=True)
'''
_STEM_OPTION_RANGES = {
    'drums_punch_db': (0., 3.),
    'other_expand_strength': (0., 1.),
    'ceiling_dbtp': (-6., -.1),
}


def validate_stem_options(options):
    """Validate stem-job extra options and clamp numeric recipe controls.

    Unknown keys, wrong types and non-finite numbers are rejected so mistakes
    fail fast (locally, before any VM allocation); in-range numeric controls
    are clamped to their documented delivery bounds.
    """
    if options is None:
        return dict(STEM_OPTION_DEFAULTS)
    if not isinstance(options, dict):
        raise ValueError('stem extra_options must be a mapping')
    unknown = sorted(set(options) - set(STEM_OPTION_DEFAULTS))
    if unknown:
        raise ValueError(f'unknown stem extra_options: {unknown}')
    out = dict(STEM_OPTION_DEFAULTS)
    if 'declip_before_stems' in options:
        value = options['declip_before_stems']
        if type(value) is not bool:
            raise ValueError('declip_before_stems must be a boolean')
        out['declip_before_stems'] = value
    if 'declip_engine' in options:
        value = options['declip_engine']
        if value not in ('aspade_v2', 'sspew'):
            raise ValueError(f"declip_engine must be 'aspade_v2' or 'sspew', got {value!r}")
        out['declip_engine'] = value
    for key, (low, high) in _STEM_OPTION_RANGES.items():
        if key in options:
            value = options[key]
            if isinstance(value, bool) or type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'{key} must be a finite number')
            out[key] = float(min(high, max(low, value)))
    return out


def validate_task_options(task, options):
    """Validate task controls before allocation and return normalized values."""
    if options is None:
        values = {}
    elif isinstance(options, dict):
        values = dict(options)
    else:
        raise ValueError(f'{task} extra_options must be a mapping')
    if task in STEM_TASKS:
        return validate_stem_options(values)
    if task == 'gpu_smoke':
        # Preserve the legacy smoke-test seam, including its old free-form
        # iterations override (the worker default remains four iterations).
        return values
    if task == 'audiosr':
        if values:
            key = sorted(values)[0]
            raise ValueError(f'audiosr does not accept neural declip option {key!r}')
        return {}
    if task != 'neural_declip':
        raise ValueError(f'unsupported Colab task: {task!r}')

    learned = values.pop('self_supervised', False)
    if type(learned) is not bool:
        raise ValueError('self_supervised must be boolean')
    if learned and set(values) - {'iterations'}:
        raise ValueError('spectral options cannot be used with self_supervised')
    unknown = sorted(set(values) - set(NEURAL_OPTION_DEFAULTS))
    if unknown:
        raise ValueError(f'unknown neural_declip extra_options: {unknown}')
    out = dict(NEURAL_OPTION_DEFAULTS)
    if 'iterations' in values:
        value = values['iterations']
        if type(value) is not int or not 1 <= value <= 64:
            raise ValueError(f'iterations must be an integer from 1 through 64, got {value!r}')
        out['iterations'] = value
    if 'clip_threshold' in values:
        value = values['clip_threshold']
        if (isinstance(value, bool) or type(value) not in (int, float)
                or not .90 <= value <= .999):
            raise ValueError(f'clip_threshold must be a finite number in [.90, .999], got {value!r}')
        out['clip_threshold'] = float(value)
    if 'n_fft' in values:
        value = values['n_fft']
        if type(value) is not int or value not in (1024, 2048, 4096):
            raise ValueError(f'n_fft must be the integer 1024, 2048 or 4096, got {value!r}')
        out['n_fft'] = value
    if learned:
        return {'self_supervised': True, 'iterations': out['iterations']}
    return out


def split_transfer(path, limit):
    """Split large artifacts for the Colab contents API; leave small ones as-is."""
    size = path.stat().st_size
    if size <= limit:
        return [path]
    parts = []
    with path.open('rb') as stream:
        for offset in range(0, size, limit):
            part = path.with_name(f'{path.name}.part{offset // limit:06d}')
            part.write_bytes(stream.read(limit))
            parts.append(part)
    path.unlink()
    return parts


def join_transfer(parts, dest):
    with dest.open('xb') as out:
        for part in parts:
            with part.open('rb') as stream:
                shutil.copyfileobj(stream, out, 1024 * 1024)
            part.unlink()


def render_worker_script(*, task, input_filename=None, output_filename=None, extra_options=None, tracks=None,
                         pack_parts=None):
    """Bind an explicit input/output list to a standalone notebook cell."""
    if task not in VALID_TASKS:
        raise ValueError(f'unsupported Colab task: {task!r}')
    tracks = [(input_filename, output_filename)] if tracks is None else tracks
    if not tracks:
        raise ValueError('empty track list')
    for source, dest in tracks:
        for name in (source, dest):
            if not name or name in ('.', '..') or Path(name).name != name or '\\' in name:
                raise ValueError(f'invalid track filename: {name!r}')
        if not dest.endswith('.flac'):
            raise ValueError('expected .flac output filename')
    # Reject invalid recipe controls locally, before any VM allocation. None
    # means defaults; other non-mapping false-y values are still type errors.
    options = validate_task_options(task, extra_options)
    cfg = json.dumps(dict(task=task, tracks=tracks, options=options,
                          pack_parts=pack_parts or [PACK_NAME]), sort_keys=True)
    program = Path(__file__).read_text(encoding='utf-8') + f'\nrun_worker(json.loads({cfg!r}))\n'
    if task == 'audiosr':
        return _AUDIOSR_BOOTSTRAP + '\nrun_isolated_audiosr(' + repr(program) + ')\n'
    return program


def _sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _require_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('Colab GPU worker requires CUDA (no CPU fallback)')
    return torch, torch.device("cuda")


def write_flac24(path, x, sr):
    """Encode at native rate/channels, rounding once, with no hidden track gain."""
    x = np.asarray(x, dtype=np.float64)
    pcm = np.rint(x * 8388608.)
    if not np.isfinite(pcm).all() or pcm.min() < -8388608 or pcm.max() >= 8388608:
        raise ValueError('invalid PCM24 delivery levels')
    packed = (pcm.astype(np.int32) << 8).astype('<i4', copy=False)
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 's32le', '-ar', str(sr),
                    '-ac', str(x.shape[1]), '-i', '-', '-c:a', 'flac', '-sample_fmt', 's32',
                    '-bits_per_raw_sample', '24', '-f', 'flac', str(path)],
                   input=packed.tobytes(), check=True)


def recombine_stems(mix, stems, transform):
    """Keep all separation error in an untouched native-grid float64 residual."""
    if set(stems) != set(STEMS):
        raise ValueError(f'expected four named stems, got {list(stems)}')
    original_sum = np.zeros(mix.shape, dtype=np.float64)
    restored_sum = np.zeros_like(original_sum)
    for name in STEMS:
        x = np.asarray(stems[name], dtype=np.float64)
        if x.shape != mix.shape or not np.isfinite(x).all():
            raise ValueError(f'invalid or misaligned {name} estimate')
        original_sum += x
        restored_sum += transform(name, x)
    residual = mix - original_sum
    return restored_sum + residual


def restore_stem(name, x, sr, *, punch_db=2.0, expand_strength=0.35):
    from scipy.signal import lfilter
    from rnext.dsp.multiband_expand import expand

    if name == 'vocals':
        return x  # No time-varying vocal gain, gating, or compression.
    if name == 'drums':
        # Compare a stereo-linked fast envelope to the recent sustain. Only
        # increase attacks, capped at punch_db regardless of separator leakage.
        level = np.max(np.abs(x), axis=1)

        def envelope(seconds):
            a = np.exp(-1 / (seconds * sr))
            return lfilter([1-a], [1., -a], level, zi=[a * level[0]])[0]

        contrast = envelope(.002) / np.maximum(envelope(.060), 1e-6)
        return x * (1 + np.clip((contrast - 1) * .12, 0, 10**(punch_db / 20) - 1))[:, None]
    return expand(x, x, sr, strength=expand_strength)


def _load_separator(task, scratch):
    """Load one four-stem model per album. Interface: [frames, 2] at model Hz."""
    torch, device = _require_cuda()
    if task == 'demucs':
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'demucs==4.0.1'], check=True)
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model = get_model('htdemucs_ft').eval()

        def separate(stereo):
            t = torch.from_numpy(np.ascontiguousarray(stereo.T))
            ref = t.mean(dim=0)
            mean, scale = ref.mean(), ref.std(unbiased=False)
            if scale < 1e-8:  # e.g. anti-phase stereo: don't divide by zero
                scale = 1.
            with torch.inference_mode():
                y = apply_model(model, ((t-mean)/scale)[None], device=device, shifts=0)[0]
            return {k: (s * scale + mean).numpy().T for k, s in zip(model.sources, y)}

        return model.samplerate, separate

    # Official four-instrument release, not a karaoke/vocal-only checkpoint.
    repo = 'https://github.com/ZFTurbo/Music-Source-Separation-Training'
    root = scratch / 'bs-roformer'
    subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'v1.0.12', repo, str(root)], check=True)
    revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != 'aef04b2e52fb3beaf25e333199f5a7236e628e7b':
        raise RuntimeError('unexpected BS-RoFormer source revision')
    config_name = 'config_bs_roformer_384_8_2_485100.yaml'
    weights = 'model_bs_roformer_ep_17_sdr_9.6568.ckpt'
    for filename, digest in (
        (config_name, 'd8afb980318d0c08b9c2e24a7adc00d4f3150320c127a7e4de861800d1321939'),
        (weights, '3e9daecd70aaed5b5a0d1f861cc4d77eaa45afb3fc6301b1cf32c1be0f5868fb'),
    ):
        urlretrieve(f'{repo}/releases/download/v1.0.12/{filename}', root / filename)
        if _sha256(root / filename) != digest:
            raise RuntimeError(f'BS-RoFormer checksum mismatch: {filename}')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ml_collections', 'omegaconf',
                    'beartype==0.14.1', 'rotary_embedding_torch==0.3.5', 'einops>=0.6.1', 'librosa'],
                   check=True)
    sys.path.insert(0, str(root))
    from utils import demix, get_model_from_config

    model, cfg = get_model_from_config('bs_roformer', root / config_name)
    model.load_state_dict(torch.load(root / weights, map_location='cpu', weights_only=True))
    model.to(device).eval()
    cfg.inference.batch_size = 1

    def separate(stereo):
        estimates = demix(cfg, model, stereo.T, device, model_type='bs_roformer')
        return {k: v.T for k, v in estimates.items()}

    return cfg.audio.sample_rate, separate


def _native_stems(mix, sr, model_sr, separate):
    """Resample only the model side chain. Align estimates before subtraction."""
    from scipy.signal import resample_poly

    divisor = math.gcd(sr, model_sr)
    up, down = model_sr // divisor, sr // divisor
    stereo = resample_poly(mix.astype(np.float32), up, down, axis=0)
    # Float64 FIR taps can promote the result; both separators expect float32.
    stereo = stereo.astype(np.float32, copy=False)
    if mix.shape[1] == 1:
        stereo = np.repeat(stereo, 2, axis=1)
    stems = separate(stereo)
    for name, y in stems.items():
        if y.shape != stereo.shape:
            raise ValueError(f'{name}: separator changed model grid')
        if mix.shape[1] == 1:
            y = y.mean(axis=1, keepdims=True)
        stems[name] = resample_poly(y, down, up, axis=0)[:len(mix)]
    return stems


def _stem_proposal(mix, sr, model_sr, separate, opts):
    """Separate and enhance one native-grid mix, preserving the dry residual."""
    from rnext.dsp.cascade_v3 import ENGINES
    from rnext.dsp.clip_detector import detect_hard_clip_v2
    from rnext.dsp.sparse import ReconstructionRejected

    declip_row = None
    if opts['declip_before_stems']:
        # Repair hard clipping on the mix BEFORE separation so the model
        # never sees clipped plateaus; the exact residual then preserves
        # whatever the separator misses of the declipped waveform.
        clip_mask, diagnosis = detect_hard_clip_v2(mix, sr, bits=24)
        declip_row = {'engine': opts['declip_engine'], 'masked_samples': int(clip_mask.sum()),
                      'applied': bool(clip_mask.any()),
                      'track_confidence': float(diagnosis.get('track_confidence', 0.))}
        if clip_mask.any():
            try:
                mix, repair_info = ENGINES[opts['declip_engine']](mix, sr, clip_mask)
                declip_row['method'] = repair_info.get('method')
            except ReconstructionRejected as exc:
                # Delivery must not die with the enhancement: keep the
                # original mix, exactly as if declip were disabled.
                declip_row.update(applied=False, rejected=str(exc))
    stems = _native_stems(mix, sr, model_sr, separate)
    y = recombine_stems(mix, stems, lambda name, x: restore_stem(
        name, x, sr, punch_db=opts['drums_punch_db'], expand_strength=opts['other_expand_strength']))
    extra = {'pre_stem_declip': declip_row} if declip_row is not None else {}
    return mix, y, extra


def _load_audiosr():
    """Load one AudioSR model and expose the package's mono float-waveform API."""
    from audiosr import build_model, super_resolution
    from scipy.io import wavfile

    model = build_model(model_name='basic', device='cuda')

    def infer(mono_path):
        # AudioSR 0.0.7 peak-normalizes each centered input block to 0.5. Undo
        # that block-local scaling so quiet songs and channels stay quiet.
        rate, channel = wavfile.read(mono_path)
        if rate != 48000 or channel.ndim != 1 or channel.dtype != np.float32:
            raise ValueError('AudioSR scratch input must be mono float32 at 48000 Hz')
        x = channel.astype(np.float64)
        offset = x.mean(dtype=np.float64)
        peak = float(np.max(np.abs(x - offset))) if len(x) else 0.
        if not math.isfinite(peak):
            raise ValueError('non-finite AudioSR input block')
        if peak < 1e-12:
            return x[None, None, :]
        result = np.asarray(super_resolution(model, str(mono_path), seed=42, ddim_steps=50,
                                             guidance_scale=3.5))
        if result.dtype.kind != 'f':
            raise ValueError(f'AudioSR returned non-floating dtype {result.dtype}')
        result = result.astype(np.float64, copy=False)
        return result * (2 * peak) + offset

    return infer


def _audiosr_proposal(mix, sr, infer, scratch):
    """Enhance every channel independently on AudioSR's native 48 kHz grid."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    source_sample_rate = sr
    source_frames = len(mix)
    divisor = math.gcd(48000, sr)
    ref = (resample_poly(mix, 48000 // divisor, sr // divisor, axis=0)
           if sr != 48000 else mix)
    if not len(ref):
        raise ValueError('empty input track')
    block = 491520      # 10.24 s, the model training context
    overlap = 11520     # 0.24 s linear crossfade between block tails/heads
    y = np.zeros((len(ref), ref.shape[1]), dtype=np.float64)
    wav = scratch / 'channel.wav'
    for channel in range(ref.shape[1]):
        out = y[:, channel]
        for start in range(0, len(ref), block - overlap):
            stop = min(start + block, len(ref))
            piece = np.ascontiguousarray(ref[start:stop, channel]).astype(np.float32)
            wavfile.write(wav, 48000, piece)
            try:
                result = np.asarray(infer(wav), dtype=np.float64)
            finally:
                wav.unlink(missing_ok=True)
            if result.ndim != 3 or result.shape[:2] != (1, 1):
                raise ValueError(f'AudioSR returned invalid shape {result.shape}')
            needed = stop - start
            v = result[0, 0]
            if len(v) < needed:
                raise ValueError(f'AudioSR truncated output: {len(v)} < {needed}')
            v = v[:needed]
            if not np.isfinite(v).all():
                raise ValueError('AudioSR returned non-finite samples')
            if start:
                n = min(overlap, needed)
                w = np.arange(1, n + 1, dtype=np.float64) / (n + 1)
                out[start:start+n] = (1-w) * out[start:start+n] + w * v[:n]
                out[start+n:stop] = v[n:]
            else:
                out[:stop] = v
            if stop == len(ref):
                break
    extra = dict(source_sample_rate=source_sample_rate, source_frames=source_frames,
                 audiosr=dict(model='basic', native_sample_rate=48000, seed=42, ddim_steps=50,
                              guidance_scale=3.5, block_frames=block, overlap_frames=overlap))
    return ref, y, extra


def _restore_album(task, tracks, scratch, out, F, options=None):
    """Prepare all tracks once, apply one album gain, then verify strict PCM24."""
    from rnext.dsp.album_profiler import pcm64, profile_track
    from rnext.dsp.cascade_v3 import Recipe, album_plan, verify_output
    from rnext.dsp.contour import true_peak_dbfs

    opts = validate_task_options(task, options)
    separate = infer = model_sr = None
    if task in STEM_TASKS:
        model_sr, separate = _load_separator(task, scratch)
    elif task == 'audiosr':
        infer = _load_audiosr()

    rows = {}
    for i, (source, dest) in enumerate(tracks):
        print(f'[mr-colab] processing track {i + 1}/{len(tracks)}: {source}', flush=True)
        path = scratch / 'audio' / source
        mix, sr = F.decode_f32(str(path), channels=None, strict=True)
        mix = pcm64(mix, sr)
        if task in STEM_TASKS:
            ref, y, extra = _stem_proposal(mix, sr, model_sr, separate, opts)
        elif task == 'neural_declip':
            ref = mix
            if opts.get('self_supervised'):
                from rnext.dsp.neural import self_supervised
                torch, device = _require_cuda()
                bits = F.ffprobe_audio(str(path))['bps'] or 24
                y, neural_meta = self_supervised(mix, sr, torch, device,
                                                  steps=opts['iterations'] * 10, bits=bits)
            else:
                y, neural_meta = _gpu_spectral_declip(mix, sr, **opts)
            extra = {'neural_declip': neural_meta}
        else:
            ref, y, extra = _audiosr_proposal(mix, sr, infer, scratch)
            sr = 48000
        y = np.asarray(y, dtype=np.float64)
        if y.shape != ref.shape or not np.isfinite(y).all():
            raise ValueError(f'{source}: invalid enhanced proposal shape or samples')
        rows[source] = dict(profile=profile_track(ref, sr),
                            mode='stem_aware' if task in STEM_TASKS else task,
                            pre_gain_tp_dbfs=true_peak_dbfs(y, sr),
                            pre_gain_max_step=float(np.max(abs(np.diff(y, axis=0)), initial=0.)),
                            input_sha256=_sha256(path), output_name=dest, **extra)
        np.save(scratch / f'{i}.npy', y, allow_pickle=False)
        path.unlink()  # no longer need this VM copy once the proposal is on disk
        del mix, ref, y

    plan = album_plan(rows, Recipe(ceiling_dbtp=opts['ceiling_dbtp']) if task in STEM_TASKS else Recipe())
    for i, (source, dest) in enumerate(tracks):
        row = rows[source]
        sr = row['profile']['sample_rate']
        proposal = scratch / f'{i}.npy'
        y = np.load(proposal, mmap_mode='r') * 10 ** (plan['album_gain_db'] / 20)
        proposal.unlink()
        target = out / dest
        write_flac24(target, y, sr)
        pcm, rate = F.decode_f32(str(target), channels=None, strict=True)
        if pcm.shape != y.shape or np.max(abs(pcm-y)) > 1./8388608:
            raise ValueError(f'{dest}: PCM24 waveform mismatch')
        row['delivery_qc'] = verify_output(pcm.astype(np.float64), rate, row, plan['ceiling_dbtp'])
        row['output_sha256'] = _sha256(target)
        row['output_bytes'] = target.stat().st_size
        if task == 'audiosr':
            # No intermediate model WAV is kept; this names the actual final delivery.
            row['audiosr_output'] = dest
        split_transfer(target, TRANSFER_BYTES)

    meta = dict(album_headroom=plan, tracks=rows)
    if task in STEM_TASKS:
        meta.update(model='htdemucs_ft' if task == 'demucs' else task, stems=list(STEMS))
        if task == 'demucs':
            meta['demucs_model'] = meta['model']
    else:
        meta['model'] = 'audiosr_basic' if task == 'audiosr' else task
    return meta


def _gpu_spectral_declip(x, sr, iterations, clip_threshold=.985, n_fft=2048):
    opts = validate_task_options('neural_declip', dict(iterations=iterations,
                                                       clip_threshold=clip_threshold,
                                                       n_fft=n_fft))
    iterations = opts['iterations']
    clip_threshold = opts['clip_threshold']
    n_fft = opts['n_fft']
    torch, device = _require_cuda()
    t = torch.from_numpy(x.T.copy()).to(device=device, dtype=torch.float32)
    mask = t.abs() >= clip_threshold
    count = int(mask.sum())
    meta = dict(iterations=iterations, clip_threshold=clip_threshold, n_fft=n_fft,
                clipped_samples_detected=count, cuda_version=torch.version.cuda,
                vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
    if not count:
        return x, meta

    fft = min(n_fft, 1 << (t.shape[-1].bit_length() - 1))
    restored = t
    if fft >= 64:
        window = torch.hann_window(fft, device=device)
        for _ in range(iterations):
            spec = torch.stft(restored, fft, window=window, return_complex=True)
            mag = spec.abs()
            flat = mag.flatten(1)
            if flat.shape[-1] <= 2**24:
                tau = torch.quantile(flat, .70, dim=-1)
            else:
                # torch.quantile rejects slices over 2**24 elements; the central
                # order statistic is the same 70% large-bin level for these long
                # full-song spectra.
                k = max(1, round(.70 * (flat.shape[-1] - 1)) + 1)
                tau = flat.kthvalue(k, dim=1).values
            tau = tau[:, None, None] * .15
            spec = (mag-tau).clamp(min=0) * spec / (mag+1e-8)
            recon = torch.istft(spec, fft, window=window, length=t.shape[-1])
            restored = torch.where(mask, recon, t)
    return restored.cpu().numpy().T, meta


def run_worker(cfg, content=Path('/content')):
    if str(content) not in sys.path:
        sys.path.insert(0, str(content))
    import rnext_features as F

    torch, _ = _require_cuda()
    start = time.monotonic()
    tracks, task = cfg['tracks'], cfg['task']
    options = cfg.get('options') or {}
    out = content / 'mr_out'
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=content) as tmp:
        scratch = Path(tmp)
        if task in ALBUM_TASKS:
            archive = content / PACK_NAME
            if len(cfg['pack_parts']) > 1:
                join_transfer([content / name for name in cfg['pack_parts']], archive)
            with ZipFile(archive) as pack:
                # Pack is assembled locally from explicit repository modules and inputs.
                for name in pack.namelist():
                    pack.extract(name, scratch)
            archive.unlink()
            sys.path.insert(0, str(scratch))
            try:
                meta = _restore_album(task, tracks, scratch, out, F, options)
            finally:
                sys.path.remove(str(scratch))
            if len(tracks) == 1:
                row = meta['tracks'][tracks[0][0]]
                meta.update(input_name=tracks[0][0], output_name=row['output_name'],
                            input_sha256=row['input_sha256'], output_sha256=row['output_sha256'],
                            sample_rate=row['profile']['sample_rate'], channels=row['profile']['channels'],
                            num_frames=row['profile']['frames'])
                if task == 'neural_declip':
                    meta.update(row.get('neural_declip', {}))
                elif task == 'audiosr':
                    meta['audiosr_output'] = row['output_name']
        else:
            (source, dest), = tracks
            path = content / source
            x, sr = F.decode_f32(str(path), channels=None, strict=True)
            iters = int(options.get('iterations', 4))
            y, meta = _gpu_spectral_declip(x, sr, iters)
            write_flac24(out / dest, y * (.94 / max(.94, float(np.max(abs(y))))), sr)
            meta.update(input_name=source, input_sha256=_sha256(path), output_name=dest,
                        output_sha256=_sha256(out / dest), sample_rate=sr,
                        channels=y.shape[1], num_frames=len(y))
    report = dict(task=task, status='ok', cuda_available=True, device='cuda',
                  gpu_name=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                  elapsed_s=round(time.monotonic()-start, 3), **meta)
    (out / 'worker_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
