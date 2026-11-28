"""Album triage on native-rate, sample-major mono/stereo PCM. No file I/O."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import signal

from rnext import features as F
from rnext.dsp.clip_detector import detect_hard_clip_v2
from rnext.dsp.contour import true_peak_dbfs


MODES = ('clean_passthrough', 'declip_preserve', 'gentle_dynamics', 'cascade_loudness_war')
# Same 30 third-octave intervals as features.band_rms_db (20 Hz–20 kHz).
BAND_EDGES = np.array(F._BANDS_HZ)


def pcm64(x, sr):
    x = np.asarray(x)
    if (x.ndim != 2 or x.shape[1] not in (1, 2) or not x.size
            or x.dtype.kind != 'f' or not np.isfinite(x).all()):
        raise ValueError('expected nonempty finite floating PCM [samples, channels]')
    if not isinstance(sr, (int, np.integer)) or sr < 4000:
        raise ValueError('K-weighting requires an integer sample rate >= 4000 Hz')
    return x.astype(np.float64, copy=False)


def spectrum_db(x, sr):
    """30-band tonal balance in dB relative to total energy (floor -100 dB).

    Average windowed *power* across channels and time, not the mono sum (which
    loses anti-phase content). Include both ends; bound FFT workspace per batch.
    """
    frame = max(16384, 2 ** int(np.ceil(np.log2(sr / 5))))
    hop = frame // 2
    window = signal.windows.hann(frame, sym=False)
    band = np.searchsorted(BAND_EDGES, np.fft.rfftfreq(frame, 1/sr), side='right')
    total = np.zeros(len(band))
    for first in range(-hop, len(x), 32 * hop):
        count = min(32, (len(x) - first + hop - 1) // hop)
        end = first + (count - 1) * hop + frame
        chunk = x[max(0, first):end]
        chunk = np.pad(chunk, ((max(0, -first), max(0, end - len(x))), (0, 0)))
        frames = np.lib.stride_tricks.sliding_window_view(chunk, frame, axis=0)[::hop]
        total += (abs(np.fft.rfft(frames * window)) ** 2).sum(axis=(0, 1))
    total[1:-1] *= 2
    powers = np.bincount(band, total, minlength=len(BAND_EDGES)+1)[1:-1]
    return 10 * np.log10(np.maximum(powers / max(float(powers.sum()), 1e-300), 1e-10))


def integrated_lufs(x, sr):
    """BS.1770 stereo/mono K-weighting and overlapping absolute/relative gates.

    None denotes insufficient duration or no block above the absolute gate.
    """
    hop = round(.1 * sr)
    if len(x) < 4 * hop:
        return None
    k = np.tan(np.pi * 1681.974450955533 / sr)
    q = .7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh ** .4996667741545416
    a = [1 + k/q + k*k, 2*(k*k-1), 1-k/q+k*k]
    y = signal.lfilter([vh + vb*k/q + k*k, 2*(k*k-vh), vh-vb*k/q+k*k], a, x, axis=0)
    k = np.tan(np.pi * 38.13547087602444 / sr)
    q = .5003270373238773
    # RLB high-pass has unit numerator, not the usual unity-Nyquist scaling.
    a = np.array([1+k/q+k*k, 2*(k*k-1), 1-k/q+k*k])
    y = signal.lfilter([1., -2., 1.], a / a[0], y, axis=0)
    energy = np.sum(y ** 2, axis=1)[:len(y)//hop*hop].reshape(-1, hop).mean(axis=1)
    blocks = np.convolve(energy, np.ones(4)/4, mode='valid')
    gated = blocks[blocks > 10 ** ((-70 + .691) / 10)]
    if not gated.size:
        return None
    return float(-.691 + 10*np.log10(gated[gated >= .1*gated.mean()].mean()))


def dynamics_metrics(x, sr):
    """Exact TT DR (single-block estimate for short clips) and ordinary crest."""
    peak = np.max(np.abs(x), axis=0)
    short = len(x) < F.BLOCK_TIME * (sr + (60 if sr == 44100 else 0))
    if short:
        rms = F.dr_rms(x)
        ratio = np.divide(peak, rms, out=np.ones_like(peak), where=rms > 0)
        dr = float(np.mean(20*np.log10(ratio)))
    else:
        with np.errstate(invalid='ignore', divide='ignore'):
            dr = F.tt_dr(x, sr)[1]
    return {'dr': dr, 'short_block_estimate': short,
            'crest_db': F.crest_db(x) if peak.any() else 0.}


def analyze_track(x, sr, bits=24):
    """Return a JSON-ready profile and the supported clipping mask for stage 2."""
    x = pcm64(x, sr)
    mask, _ = detect_hard_clip_v2(x, sr, bits=bits)
    # The detector includes isolated threshold crossings in its solver mask;
    # only adjacent same-polarity pairs count as actual plateau samples.
    pair = mask[:-1] & mask[1:] & (np.signbit(x[:-1]) == np.signbit(x[1:]))
    flat = np.zeros_like(mask)
    flat[:-1] |= pair
    flat[1:] |= pair
    peak = np.max(np.abs(x), axis=0)
    brickwall = (np.abs(x) >= peak * 10**(-.5/20)) & (peak > 0)
    dynamics = dynamics_metrics(x, sr)
    dr = dynamics['dr']
    lufs = integrated_lufs(x, sr)
    if not peak.any() or (dr >= 11 and not mask.any()):
        mode = 'clean_passthrough'
    elif dr <= 6.5 and lufs is not None and lufs > -24:
        mode = 'cascade_loudness_war'
    elif mask.any():
        mode = 'declip_preserve'
    elif lufs is None:
        mode = 'clean_passthrough'
    else:
        mode = 'gentle_dynamics'
    return {'classification': mode, 'sample_rate': int(sr), 'frames': len(x),
            'channels': x.shape[1], **dynamics, 'lufs_i': lufs, 'tp_dbfs': true_peak_dbfs(x, sr),
            'plateau_density': float(flat.mean()), 'brickwall_density': float(brickwall.mean()),
            'spectrum_db': spectrum_db(x, sr).tolist()}, mask


def profile_track(x, sr, bits=24):
    return analyze_track(x, sr, bits)[0]


def release_summary(profiles):
    """Summarize native-rate measurements without resampling/concatenating tracks.

    DR, crest, loudness and tonal balance describe the typical track, TP the
    worst case. Densities are fractions of the release's channel samples.
    """
    profiles = list(profiles)
    if not profiles:
        raise ValueError('empty album')
    counts = Counter(p['classification'] for p in profiles)
    samples = [p['frames'] * p['channels'] for p in profiles]
    loudness = [p['lufs_i'] for p in profiles if p['lufs_i'] is not None]
    return {'classification': max(MODES, key=lambda mode: counts[mode]),
            'median_track_dr': float(np.median([p['dr'] for p in profiles])),
            'median_track_crest_db': float(np.median([p['crest_db'] for p in profiles])),
            'median_track_lufs_i': float(np.median(loudness)) if loudness else None,
            'max_tp_dbfs': max(p['tp_dbfs'] for p in profiles),
            'median_track_spectrum_db': np.median([p['spectrum_db'] for p in profiles], axis=0).tolist(),
            **{k: float(np.average([p[k] for p in profiles], weights=samples))
               for k in ('plateau_density', 'brickwall_density')}}


def profile_album(tracks, workers=2):
    """Profile {track_id: (pcm, sample_rate)} concurrently, preserving order."""
    if workers < 1 or not tracks:
        raise ValueError('expected tracks and a positive worker count')
    with ThreadPoolExecutor(max_workers=min(workers, len(tracks))) as pool:
        profiles = dict(zip(tracks, pool.map(lambda item: profile_track(*item), tracks.values())))
    return {**release_summary(profiles.values()), 'tracks': profiles}
