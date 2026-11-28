"""Offline zero-phase four-band expansion with a stereo-linked attack detector."""
import numpy as np
from scipy import signal

from rnext.dsp.album_profiler import BAND_EDGES, spectrum_db


CROSSOVERS = (140., 800., 4500.)
ANCHOR_DB = .8


def split_bands(x, sr):
    """Complementary bands, in order of increasing frequency. Sum equals input.

    Differences of nested zero-phase lowpasses avoid independent crossover
    phase rotations. A crossover above Nyquist leaves its upper bands empty.
    """
    previous = 0.
    for freq in CROSSOVERS:
        if freq < sr / 2:
            sos = signal.butter(2, freq, fs=sr, output='sos')
            low = signal.sosfiltfilt(sos, x, axis=0, padlen=min(15, len(x)-1))
        else:
            low = x
        yield low - previous
        previous = low
    yield x - previous


def _band_blocks(x, sr, hop):
    # Two passes over overlapping blocks trade three cheap lowpasses for not
    # keeping four full stereo tracks per album worker. Discard filter edges.
    block = 1024 * hop
    halo = round(.08 * sr)  # >45 time constants at the lowest crossover
    for start in range(0, len(x), block):
        end = min(start + block, len(x))
        lo, hi = max(0, start-halo), min(len(x), end+halo)
        yield start, end, [b[start-lo:end-lo] for b in split_bands(x[lo:hi], sr)]


def _attack_gains(x, sr, hop, strength):
    frames = np.empty((4, (len(x)+hop-1)//hop))
    for start, end, bands in _band_blocks(x, sr, hop):
        offsets = np.arange(0, end-start, hop)
        for i, band in enumerate(bands):
            energy = np.mean(band**2, axis=1)
            frames[i, start//hop:start//hop + len(offsets)] = (
                np.add.reduceat(energy, offsets) / np.minimum(hop, len(band)-offsets))
    # Channel-linked RMS follows energy, not waveform polarity. A causal
    # background estimate cannot anticipate and cancel the onset of a drum.
    decay = np.exp(-hop / (.085 * sr))
    slow, _ = signal.lfilter([1-decay], [1., -decay], frames, zi=decay*frames[:, :1])
    floor = np.maximum(1e-20, frames.max(axis=1, keepdims=True)*1e-5)
    onsets = np.clip(10*np.log10((frames+floor)/(slow+floor)) - 1.5, 0., 12.)
    # Reject crossover leakage: an isolated voice must not trigger a broadband
    # attack just because its low-level skirts follow the same syllables.
    share = frames / np.maximum(1e-20, frames.sum(axis=0))
    onsets *= np.clip((share - .001) / .009, 0., 1.)
    coincidence = np.minimum(np.maximum(onsets[0], onsets[3]), np.sort(onsets, axis=0)[-2])
    # Most of the boost stays in the bands that actually attacked. A steady
    # midrange over a kick/snare receives at most a small linked lift.
    linked = np.minimum(2., .75*coincidence)
    return strength * np.minimum(14., linked + 2.*np.minimum(onsets, 1.5*coincidence))


def _match_rms(x, reference):
    energy = np.einsum('ij,ij->', x, x)
    if energy > 0:
        x *= np.sqrt(np.einsum('ij,ij->', reference, reference) / energy)
    return x


def spectral_anchor(source, y, sr, target=None):
    """Close the loop on measured level-independent 30-band power, not EQ gains."""
    target = spectrum_db(source, sr) if target is None else np.asarray(target)
    taps = 2 ** int(np.ceil(np.log2(sr/6))) + 1
    edges = BAND_EDGES[:-1]
    active = edges < sr/2
    centres = np.sqrt(edges[active] * np.minimum(BAND_EDGES[1:][active], sr/2))
    for _ in range(8):
        error = target - spectrum_db(y, sr)
        if np.max(abs(error)) <= ANCHOR_DB - .03:
            break
        db = np.clip(error[:len(centres)], -9., 9.)
        # Flat shelves at the ends; symmetric FIR convolution has no net delay.
        curve = 10 ** (np.r_[db[0], db, db[-1]] / 20)
        fir = signal.firwin2(taps, np.r_[0., centres, sr/2], curve, fs=sr)
        y = signal.oaconvolve(y, fir[:, None], mode='same', axes=0)
    else:
        # Very narrow tones cannot always be corrected without sidebands.
        # Back off processing rather than silently exceeding the tonal budget.
        y = _match_rms(y, source)
        for wet in (.75, .5, .25, .125, .0625, 0.):
            blend = wet*y + (1-wet)*source
            if np.max(abs(target - spectrum_db(blend, sr))) <= ANCHOR_DB - .03:
                y = blend
                break
    return _match_rms(y, source)


def expand(source, repaired, sr, strength=1., target=None):
    """Recover attack contrast relative to each band's recent sustain level.

    Coincidence in bass/treble and a second band distinguishes percussive
    attacks from level modulation in a lone vocal band. Interpolate the linked
    gains in time; no instantaneous sample waveshaping or synthetic impulses.
    """
    hop = max(1, round(.004 * sr))
    gains_db = _attack_gains(repaired, sr, hop, strength)
    centres = np.arange(gains_db.shape[1])*hop + (hop-1)/2
    y = np.zeros_like(repaired)
    for start, end, bands in _band_blocks(repaired, sr, hop):
        indices = np.arange(start, end)
        for band, gain in zip(bands, gains_db):
            envelope = 10 ** (np.interp(indices, centres, gain) / 20)
            y[start:end] += band * envelope[:, None]
    return spectral_anchor(source, y, sr, target)
