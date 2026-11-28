"""CPU restoration cascade. Prepare every track before committing one album gain."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import json
import math

import numpy as np

from rnext.dsp.album_profiler import (
    MODES, analyze_track, dynamics_metrics, pcm64, release_summary, spectrum_db,
)
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.declip_methods import declip_aspade, declip_ss_pew
from rnext.dsp.multiband_expand import ANCHOR_DB, expand


ENGINES = {'aspade_v2': declip_aspade, 'sspew': declip_ss_pew}


def _number(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def _validate_options(opts):
    if opts['mode'] not in ('auto', *MODES):
        raise ValueError(f"unknown cascade mode: {opts['mode']}")
    if opts['declip_engine'] not in tuple(ENGINES):
        raise ValueError(f"unknown cascade declip_engine: {opts['declip_engine']}")
    if not _number(opts['strength'], 0, 1.5):
        raise ValueError('strength must be in [0, 1.5]')


@dataclass
class Recipe:
    """Album defaults. Overrides keyed by exact track ID may not change headroom.

    Example: {"ceiling_dbtp": -1, "track_overrides": {"02.flac":
    {"mode": "declip_preserve", "declip_engine": "sspew"}}}.
    """
    ceiling_dbtp: float = -1.
    declip_engine: str = 'aspade_v2'
    strength: float = 1.
    mode: str = 'auto'
    track_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        if not _number(self.ceiling_dbtp, -60, -.001):
            raise ValueError('ceiling_dbtp must be between -60 and -0.001')
        if not isinstance(self.track_overrides, dict):
            raise ValueError('track_overrides must be an object keyed by track ID')
        _validate_options(self.defaults())
        for name, override in self.track_overrides.items():
            if (not isinstance(name, str) or not isinstance(override, dict)
                    or override.keys() - self.defaults().keys()):
                raise ValueError(f'invalid track override: {name}')
            _validate_options(self.options(name))

    def defaults(self):
        return {'mode': self.mode, 'strength': self.strength, 'declip_engine': self.declip_engine}

    def options(self, name):
        return {**self.defaults(), **self.track_overrides.get(name, {})}

    def check_tracks(self, names):
        unknown = self.track_overrides.keys() - set(names)
        if unknown:
            raise ValueError(f'recipe overrides not in album: {sorted(unknown)}')

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    @classmethod
    def from_json(cls, text):
        try:
            return cls(**json.loads(text))
        except TypeError as exc:
            raise ValueError(f'invalid recipe: {exc}') from exc


def _max_step(x):
    return float(np.max(abs(np.diff(x, axis=0)), initial=0.))


def prepare_track(name, x, sr, recipe, bits=24):
    """Stages 1–3: return float64 pre-gain PCM and a serializable decision record."""
    source = pcm64(x, sr)
    profile, mask = analyze_track(source, sr, bits)
    opts = recipe.options(name)
    mode = profile['classification'] if opts['mode'] == 'auto' else opts['mode']
    y, repair = source, None
    if mode != 'clean_passthrough' and mask.any():
        y, repair = ENGINES[opts['declip_engine']](source, sr, mask)
    if mode in ('gentle_dynamics', 'cascade_loudness_war'):
        strength = opts['strength'] * (.25 if mode == 'gentle_dynamics' else 1.)
        y = expand(source, y, sr, strength, profile['spectrum_db'])
    return y, {'mode': mode, 'options': opts, 'profile': profile, 'repair': repair,
               'pre_gain_tp_dbfs': true_peak_dbfs(y, sr), 'pre_gain_max_step': _max_step(y)}


def album_plan(reports, recipe):
    """One attenuation-only gain; reserve a small margin for 24-bit delivery."""
    tp = max(r['pre_gain_tp_dbfs'] for r in reports.values())
    step = max(r['pre_gain_max_step'] for r in reports.values())
    # A quantization step is an absolute amplitude, not a fraction of TP.
    # Keep at least four 24-bit LSBs even for unusually low recipe ceilings.
    ceiling_amp = 10 ** (recipe.ceiling_dbtp / 20)
    safe_tp = min(recipe.ceiling_dbtp - .0001, 20 * math.log10(ceiling_amp - 4./8388608))
    gain = min(0., safe_tp - tp)
    if step > .94999:
        gain = min(gain, 20*math.log10(.94999/step))
    return {'album_gain_db': gain, 'ceiling_dbtp': recipe.ceiling_dbtp,
            **release_summary(r['profile'] for r in reports.values())}


def verify_output(y, sr, row, ceiling):
    """Measure the actual float64 output; never accept on rounded report values."""
    if y.dtype != np.float64 or not np.isfinite(y).all():
        raise ValueError('QC: output must be finite float64 PCM')
    profile = row['profile']
    if y.shape != (profile['frames'], profile['channels']) or sr != profile['sample_rate']:
        raise ValueError('QC: sample count, channels or rate changed')
    tp = true_peak_dbfs(y, sr)
    spikes = int(np.count_nonzero(np.max(abs(np.diff(y, axis=0)), axis=1) > .95))
    if tp > ceiling or spikes or np.max(abs(y)) >= 1.:
        raise ValueError(f'QC: peak or spike gate failed: {tp=} {spikes=}')
    drift = float(np.max(abs(spectrum_db(y, sr) - row['profile']['spectrum_db'])))
    if row['mode'] in ('cascade_loudness_war', 'gentle_dynamics') and drift > ANCHOR_DB:
        raise ValueError(f'QC: spectral deviation {drift:.4f} exceeds {ANCHOR_DB} dB')
    return {'tp_dbfs': tp, 'spikes': spikes, 'max_spectral_drift_db': drift,
            **dynamics_metrics(y, sr)}


def finish_track(y, sr, row, plan):
    output = y * 10 ** (plan['album_gain_db'] / 20)
    row['qc'] = verify_output(output, sr, row, plan['ceiling_dbtp'])
    return output


def run_album(tracks, recipe=None, workers=2):
    """Restore {ID: (PCM, Hz)}; return {ID: float64 PCM} and album/track report."""
    recipe = Recipe() if recipe is None else recipe
    if not tracks or workers < 1:
        raise ValueError('expected tracks and a positive worker count')
    recipe.check_tracks(tracks)

    def prepare(name):
        x, sr = tracks[name]
        return prepare_track(name, x, sr, recipe)

    with ThreadPoolExecutor(max_workers=min(workers, len(tracks))) as pool:
        prepared = dict(zip(tracks, pool.map(prepare, tracks)))
    rows = {name: pair[1] for name, pair in prepared.items()}
    plan = album_plan(rows, recipe)
    outputs = {name: finish_track(y, tracks[name][1], row, plan)
               for name, (y, row) in prepared.items()}
    return outputs, {**plan, 'recipe': asdict(recipe), 'tracks': rows}
