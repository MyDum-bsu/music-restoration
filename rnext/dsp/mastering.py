"""Blind, consistent multiresolution declipping. All PCM is [samples, channels].

Alternate Parseval STFT resolutions while progressively reducing a Wiener
noise floor. Pool energy in *time* to protect sustained partials. A projection
after each update fixes reliable samples and constrains the sign of each repair.
No reference waveforms, file names, training corpus or online models are used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft

from rnext.dsp.clip_detector import detect_hard_clip_v2
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.declip_methods import _enforce_consistency, _rate_scaled_frame, _validate_inputs
from rnext.dsp.sparse import ReconstructionRejected

ENGINE = "multiscale_v4"
DEFAULT_ITERATIONS = 400
EXTENDED_ITERATIONS = 640
CEILING = -1.0
# Permit a few quantization steps and a small discrepancy between TP meters.
DELIVERY_TARGET = -1.06


def supported_peaks(x, sr, bits, mask):
    """Veto sampled sinusoids and sections lacking reliable amplitude information.

    A sine with its crest halfway between samples has a two-sample plateau
    every cycle. Even with a DC offset its first differences obey
    d[n-1] + d[n+1] = 2 cos(w) d[n]. A hard corner breaks that identity.
    The absolute sum of the four error coefficients is at most eight.
    Allow 1.5 LSB per sample for rounding and triangular dither.
    """
    if not mask.any():
        return mask
    checked = mask.copy()
    width = max(1024, round(sr / 2))
    lsb = 2.**(1 - min(24, max(8, int(bits or 24))))
    for channel in range(x.shape[1]):
        for start in range(0, len(x), width):
            section = checked[start:start+width, channel]
            if not section.any():
                continue
            # Include context before a short final chunk.
            region = slice(max(0, min(start, len(x)-width)), start+width)
            samples = x[region, channel]
            reliable = samples[~mask[region, channel]]
            if not reliable.size or np.ptp(reliable) <= 3*lsb:
                section[:] = False
                continue
            delta = np.diff(samples.astype(np.float64))
            middle = delta[1:-1]
            energy = np.einsum("i,i->", middle, middle)
            if len(middle) < 64 or energy == 0:
                continue
            sides = delta[:-2] + delta[2:]
            coefficient = np.einsum("i,i->", sides, middle) / energy
            if abs(coefficient) <= 2 and np.max(abs(sides - coefficient*middle)) <= 12*lsb:
                section[:] = False
    return checked


def detect_supported_clip(x, sr, bits):
    """Keep the raw detector diagnostics and distinguish vetoed evidence."""
    raw, diagnosis = detect_hard_clip_v2(x, sr, bits=bits)
    mask = supported_peaks(x, sr, bits, raw)
    count = int(mask.sum())
    if count != diagnosis["masked_samples"]:
        diagnosis["ambiguous_samples"] = diagnosis["masked_samples"] - count
        diagnosis["masked_samples"] = count
    return mask, diagnosis


class _Transform:
    """Tight Hann frame, redundancy four. Include both partial end windows."""
    def __init__(self, source, frame):
        self.hop = hop = frame // 4
        self.region = slice(frame, frame + len(source))
        self.window = (np.hanning(frame + 1)[:-1] / np.sqrt(1.5)).astype(np.float32)
        self.buffer = np.zeros(((len(source) + hop - 1) // hop + 8) * hop, dtype=np.float32)
        self.frames = np.lib.stride_tricks.sliding_window_view(self.buffer, frame)[::hop]
        amplitude = np.sqrt(np.sum(abs(self.analyze(source))**2, axis=1, keepdims=True)) * .5
        peak = float(amplitude.max())
        # Blend local and block energy geometrically. Very quiet frames should
        # not amplify round-off into a second noise floor in the tail.
        self.scale = np.maximum(amplitude, .03 * peak)**.9 * np.float32(peak**.1)

    def analyze(self, x):
        self.buffer[self.region] = x
        return fft.rfft(self.frames * self.window)

    def synthesize(self, spectrum):
        frames = fft.irfft(spectrum) * self.window
        self.buffer.fill(0)
        for offset in range(4):
            segment = frames[offset::4].ravel()
            i = offset * self.hop
            self.buffer[i:i+len(segment)] += segment
        return self.buffer[self.region]


def _solve(source, mask, frames, iterations):
    # Work near unit scale to keep the accelerated gradient in single precision.
    scale = float(abs(source).max())
    guess = (source / scale).astype(np.float32)
    idx = np.flatnonzero(mask)
    sign = np.sign(guess[idx])
    floor = abs(guess[idx])
    current = guess[idx].copy()
    transforms = [_Transform(guess, n) for n in frames]
    for i, threshold in enumerate(np.geomspace(.05, .00003, iterations)):
        transform = transforms[i % len(transforms)]
        z = transform.analyze(guess)
        energy = z.real**2 + z.imag**2
        for _ in range(2):
            energy[1:-1] = .33 * (energy[:-2] + energy[2:]) + .34 * energy[1:-1]
        noise = (np.float32(threshold) * transform.scale)**2
        gradient = transform.synthesize(z * (noise / (energy + noise)))
        proposal = guess[idx] - 1.23 * gradient[idx]
        update = sign * np.maximum(floor, sign * proposal)
        guess[idx] = update + .93 * (update - current)
        current = update
    result = source.copy()
    result[idx] = current.astype(np.float64) * scale
    return result


@dataclass(frozen=True, eq=False)
class ReconstructionBlock:
    """One independent channel section before the deterministic overlap blend."""
    channel: int
    start: int
    source: np.ndarray
    mask: np.ndarray
    frames: tuple[int, ...]
    iterations: int

    def solve(self):
        return _solve(self.source, self.mask, self.frames, self.iterations)


def multiscale_declip(x, sr, mask, *, iterations=DEFAULT_ITERATIONS, block_seconds=9.0, execute=None):
    """Return pre-gain PCM and metadata. Blocks overlap with complementary weights."""
    _validate_inputs(x, sr, mask)
    if type(iterations) is not int or iterations < 1 or not np.isfinite(block_seconds) or block_seconds <= 0:
        raise ValueError("invalid solver budget")
    frame = _rate_scaled_frame(sr, 8192, min_frame=1024, max_frame=16384)
    frames = (frame, frame * 2, frame // 2)
    block = max(8 * frame, min(524288, round(sr * block_seconds)))
    overlap = 3 * frame
    step = block - overlap
    y = x.copy()
    solved = 0
    for channel in range(x.shape[1]):
        for start in range(0, max(1, len(x) - overlap), step):
            section = slice(start, min(start + block, len(x)))
            local = mask[section, channel]
            if not local.any():
                continue
            source = x[section, channel]
            part = ReconstructionBlock(channel, start, source, local, frames, iterations)
            candidate = part.solve() if execute is None else execute(part)
            if start:
                n = min(overlap, len(candidate))
                weight = np.sin(np.linspace(0., np.pi/2, n))**2
                previous = y[start:start+n, channel]
                candidate[:n] = previous * (1 - weight) + candidate[:n] * weight
            y[section, channel] = candidate
            solved += 1
    y = _enforce_consistency(y, x, mask)
    return y, {"method": ENGINE, "frames": list(frames), "iterations": iterations,
               "solved_blocks": solved, "masked_samples": int(mask.sum()),
               "reliable_samples_preserved": True}


def propose(x, sr, *, bits=24, mask=None, execute=None, iterations=DEFAULT_ITERATIONS):
    """Return PCM before headroom, a blind mask and a JSON-ready decision."""
    if mask is None:
        mask, diagnosis = detect_supported_clip(x, sr, bits)
    else:
        _validate_inputs(x, sr, mask)
        diagnosis = {"detector": "supplied", "masked_samples": int(mask.sum())}
    report = {"clip_diagnosis": diagnosis, "listening_verdict": "not_evaluated"}
    if not mask.any():
        return x.copy(), mask, {**report, "status": "kept_original", "reason": "no_hard_clip"}
    try:
        y, info = multiscale_declip(x, sr, mask, execute=execute, iterations=iterations)
        if not np.array_equal(y[~mask], x[~mask]):
            raise ReconstructionRejected("reliable samples changed")
        if np.max(abs(y)) > 8 * np.max(abs(x)):
            raise ReconstructionRejected("implausible reconstructed peak")
    except ReconstructionRejected as exc:
        return x.copy(), mask, {**report, "status": "qc_fallback_original", "reason": str(exc)}
    if np.array_equal(y, x):
        return x.copy(), mask, {**report, "status": "kept_original", "reason": "no_change"}
    return y, mask, {**report, "status": "processed_candidate", "repair": info}


def restore(x, sr, *, bits=24):
    """Standalone benchmark rendition. Album delivery applies its gain after QA."""
    y, _, report = propose(x, sr, bits=bits)
    if report["status"] == "processed_candidate":
        tp = true_peak_dbfs(y, sr)
        gain = min(0., DELIVERY_TARGET - tp)
        y = (y * 10**(gain/20)).astype(x.dtype)
        report["repair"].update(pre_gain_tp_dbfs=tp, output_gain_db=gain)
    return y, report
