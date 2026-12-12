"""Forensic triage, bounded wet mix, decoded-output and inter-track safety checks."""
from __future__ import annotations

import subprocess

import numpy as np

from rnext.album import peaks
from rnext.album.pcm import decode
from rnext.album.critic import worst_delta_pair
from rnext.album.peaks import edge_peak
from rnext.cloud.colab_worker import write_flac24
from rnext.dsp.album_profiler import analyze_track, dynamics_metrics, integrated_lufs
from rnext.dsp.clip_detector import detect_hard_clip_v2
from rnext.dsp.contour import true_peak_dbfs
from rnext.dsp.mastering import (
    CEILING, DEFAULT_ITERATIONS, DELIVERY_TARGET, multiscale_declip, propose, supported_peaks,
)
from rnext.dsp.neural import validation_clip, validation_errors
from rnext.dsp.stereo_safety import stereo_lr_correlation

MAX_ARC_LU = .5
LSB = 1 / 8388608


def correlation(x):
    return stereo_lr_correlation(x) if x.shape[1] == 2 else None


def persistent_dc(x, sr):
    """Only correct a stable bias across 250 ms windows, never chase a kick drum."""
    hop = sr // 4
    n = len(x) // hop
    if n < 4:
        return [0.] * x.shape[1]
    means = x[:n*hop].reshape(n, hop, -1).mean(axis=1, dtype=np.float64)
    median = np.median(means, axis=0)
    spread = np.percentile(abs(means - median), 90, axis=0)
    return np.where((abs(median) >= .01) & (spread < abs(median)*.25), median, 0.).tolist()


def _extend_plateaus(x, sr, bits, mask):
    """Catch a level change inside a long detection window.

    Earlier undamaged peaks above a later clipping threshold can hide the
    onset of flat-topping. A shorter window must independently confirm
    the same channel, polarity and plateau level. It can never initiate
    processing on a clean recording or mark an unsupported channel.
    """
    if not mask.any() or len(x) < sr:
        return mask
    result = mask.copy()
    for c in range(x.shape[1]):
        known = mask[:, c]
        if not known.any():
            continue
        samples = x[:, c]
        possible = np.zeros(len(samples), dtype=bool)
        for sign in (-1, 1):
            v = samples * sign
            peaks = v[known & (v > 0)]
            if len(peaks) < 16:
                continue
            level = float(np.median(peaks))
            tol = 3 * max(2.**(1-bits), level*1e-7)
            if v.max() <= level + 8*tol or np.mean(abs(peaks-level) <= tol) < .90:
                continue
            near = (abs(v - level) <= tol) & ~known
            if np.count_nonzero(near[1:] & near[:-1]) >= 8:
                possible |= near
        if possible.any():
            local, _ = detect_hard_clip_v2(x[:, c:c+1], sr, bits=bits, window_s=.5, hop_s=.125)
            result[:, c] |= local[:, 0] & possible
    return result


def diagnose(path, bits, dest):
    """Persist the exact blind mask separately from the human-readable diagnosis."""
    x, sr = decode(path)
    profile, mask = analyze_track(x, sr, bits)
    initial = int(mask.sum())
    mask = _extend_plateaus(x, sr, bits, mask)
    extended = int(mask.sum())
    if extended > initial:
        profile["additional_plateau_samples"] = extended - initial
    mask = supported_peaks(x, sr, bits, mask)
    supported = int(mask.sum())
    if supported < extended:
        profile["ambiguous_samples"] = extended - supported
    if extended > initial or supported < extended:
        pair = mask[1:] & mask[:-1] & (np.signbit(x[1:]) == np.signbit(x[:-1]))
        flat = np.zeros_like(mask)
        flat[:-1] = pair
        flat[1:] |= pair
        profile["plateau_density"] = float(flat.mean())
    if not np.isfinite(profile["dr"]):
        profile["dr"] = None  # A silent channel can make TT DR undefined.
    np.packbits(mask).tofile(dest / "clip.mask")
    dc = persistent_dc(x, sr)
    # A narrow dynamic range, negative L/R correlation or low bandwidth alone
    # is never evidence that automatic processing would help this recording.
    evidence = "hard_clip" if mask.any() else "dc_offset" if any(dc) else "preserve"
    return {**profile, "evidence": evidence, "bits": bits, "dc": dc,
            "correlation": correlation(x), "masked_samples": supported}


def read_mask(diagnosis, x):
    bits = np.fromfile(diagnosis.path / "clip.mask", dtype=np.uint8)
    return np.unpackbits(bits, count=x.size).astype(bool).reshape(x.shape)


def _edge_envelope(y, source, sr, left, right):
    """Flatten only the correction signal next to a neighbour. Keep the source slope."""
    n = min(len(y) // 2, max(64, round(sr*.005)))
    if not n:
        return
    wet = np.zeros((n, 1))
    wet[16:, 0] = np.sin(np.linspace(0, np.pi/2, max(0, n - 16)))**2
    for enabled, sl in ((left, slice(None, n)), (right, slice(-1, -n-1, -1))):
        if enabled:
            y[sl] = source[sl] + wet * (y[sl] - source[sl])


def _limits(x, y, sr, profile, *, preserve_gain):
    if x.shape != y.shape or not np.isfinite(y).all():
        return ["invalid_pcm"], {}
    corr = correlation(y)
    orig = profile["correlation"]
    reasons = []
    if orig is not None and (corr is None or corr < orig - .02 or corr > orig + .06):
        reasons.append("phase_correlation")
    source_level = profile["lufs_i"]
    level = integrated_lufs(y, sr)
    change = 0.
    if source_level is not None:
        if level is None:
            reasons.append("lost_signal")
        else:
            change = level - source_level
            if abs(change) > MAX_ARC_LU / 2 - .005:
                reasons.append("dynamic_arc")
    peak = true_peak_dbfs(y, sr)
    if preserve_gain and peak > max(profile["tp_dbfs"], DELIVERY_TARGET):
        reasons.append("shared_headroom")
    if peak > profile["tp_dbfs"] + 18 and peak > -120:
        reasons.append("peak_growth")
    # Gate new isolated jumps separately from large legitimate source transients.
    step = 0.
    excess = 0.
    for left in range(0, len(y)-1, 524288):
        sl = slice(left, left+524289)
        jumps = abs(np.diff(y[sl], axis=0))
        step = max(step, float(jumps.max()))
        excess = max(excess, float((jumps - np.maximum(.95, abs(np.diff(x[sl], axis=0)) + .05)).max()))
    if excess > 0:
        reasons.append("new_spike")
    return reasons, {"candidate_lufs": level, "change_lu": change, "pre_gain_tp": peak,
                     "correlation": corr, "largest_step": step}


def _stable_improvement(cpu, neural):
    """Demand repeatable proxy wins. No single transient may decide the track."""
    if (neural.shape != cpu.shape or not np.isfinite(neural).all() or (neural < 0).any()
            or not np.isfinite(cpu).all() or (cpu < 0).any()):
        return False
    active = (cpu + neural) > 0
    wins = np.count_nonzero(neural < .95 * cpu)
    if active.sum() < 4 or wins <= active.sum() / 2:
        return False
    # Retain a 5% error advantage when any one time block is omitted.
    return bool(np.all(neural.sum() - neural < .95 * (cpu.sum() - cpu)))


def _select_learned(x, mask, sr, gpu_file, gpu_row, gain_db, *, iterations=DEFAULT_ITERATIONS):
    """Compare errors on the exact same additional clipping of known reliable peaks."""
    info = gpu_row["neural_declip"]
    if not info.get("validated"):
        return None, {"selection": "cpu", "reason": info.get("reason", "unvalidated")}
    if info.get("clipped_samples_detected") != int(mask.sum()):
        return None, {"selection": "cpu", "reason": "repair_mask_mismatch"}
    target, test, score, _ = validation_clip(x, mask, info["level"])
    if score.sum() < 64 or score.sum() != info["validation_samples"]:
        return None, {"selection": "cpu", "reason": "validation_mask_mismatch"}
    reference, _ = multiscale_declip(test, sr, test != target, iterations=iterations)
    err = np.mean((target[score] - test[score])**2)
    ratio = float(np.mean((target[score] - reference[score])**2) / max(err, 1e-20))
    audit = {"cpu_mse_ratio": ratio, "neural_mse_ratio": info["validation_mse_ratio"],
             "selection": "cpu"}
    if not (0 <= info["validation_mse_ratio"] < .95 * ratio):
        return None, audit
    cpu = validation_errors(target, score, reference)
    neural = np.asarray(info.get("validation_block_sse", []), dtype=np.float64)
    expected = info["validation_mse_ratio"] * err * score.sum()
    if (not _stable_improvement(cpu, neural)
            or not np.isclose(neural.sum(), expected, rtol=1e-3, atol=1e-18)):
        return None, {**audit, "reason": "unstable_validation_advantage"}
    gpu, rate = decode(gpu_file)
    if rate != sr or x.shape != gpu.shape:
        return None, {**audit, "reason": "gpu_misalignment"}
    if not -24 <= gain_db <= 0:
        return None, {**audit, "reason": "gpu_invalid_gain"}
    y = gpu.astype(np.float64) / 10**(gain_db/20)
    if np.max(abs(y[~mask]-x[~mask]), initial=0) > 2*LSB / 10**(gain_db/20):
        return None, {**audit, "reason": "gpu_unmasked_changes"}
    y[~mask] = x[~mask]
    y[mask] = np.sign(x[mask]) * np.maximum(abs(y[mask]), abs(x[mask]))
    return y.astype(x.dtype), {**audit, "selection": "neural"}


def tune(path, diagnosis, dest, *, left=False, right=False, preserve_gain=False, gpu=None,
         execute=None, iterations=DEFAULT_ITERATIONS):
    """Generate at most one deliverable proposal. An invalid result automatically abstains."""
    p = diagnosis.data
    if p["evidence"] == "preserve":
        return {"status": "kept_original", "reason": "no_verified_defect"}
    x, sr = decode(path)
    mask = read_mask(diagnosis, x)
    y = None
    audit = {}
    if gpu and mask.any():
        try:
            y, audit = _select_learned(x, mask, sr, *gpu, iterations=iterations)
        except (KeyError, ValueError, TypeError, OSError, subprocess.SubprocessError) as exc:
            audit = {"selection": "cpu", "reason": "unusable_gpu_candidate", "error": type(exc).__name__}
    if y is None:
        y, _, decision = propose(x, sr, bits=p["bits"], mask=mask, execute=execute, iterations=iterations)
    else:
        decision = {"status": "processed_candidate", "repair": {"method": "self_supervised_conv1d"}}
    if audit:
        decision["validation"] = audit
    if any(p["dc"]):
        y = (y - np.asarray(p["dc"])).astype(x.dtype)
        decision.update(dc_removed=p["dc"], status="processed_candidate")
    if decision["status"] != "processed_candidate":
        return decision
    # Recovered peaks add energy. Remove only the excess above this track's
    # own source level before comparing mixes. The later headroom adjustment
    # is shared by the entire album. Never lift soft passages or clean inputs.
    level = integrated_lufs(y, sr)
    if mask.any() and level is not None and p["lufs_i"] is not None:
        compensation = min(0., p["lufs_i"] - level)
        if compensation < -6.:
            return {"status": "qc_fallback_original", "reason": "excessive_level_change"}
        if compensation < -.04:
            y = y * np.float32(10**(compensation/20))
            decision["repair_level_match_db"] = compensation
    _edge_envelope(y, x, sr, left, right)
    rejected = []
    for wet in (1., .75, .5, .25, .125):
        trial = y if wet == 1 else x + np.float32(wet)*(y - x)
        failures, metrics = _limits(x, trial, sr, p, preserve_gain=preserve_gain)
        if not failures and not np.array_equal(trial, x):
            np.save(dest / "candidate.npy", trial, allow_pickle=False)
            return {**decision, **metrics, "wet": wet, "rejected": rejected}
        rejected.append({"wet": wet, "reasons": failures})
    return {"status": "qc_fallback_original", "reason": "candidate_limits", "rejected": rejected}


def listen(path, track, proposal, critic, dest):
    """Veto any uncertain or negative response. Never silently downgrade a live check to mock."""
    if proposal.data["status"] != "processed_candidate":
        return {"accepted": False, "status": "no_candidate"}
    x, sr = decode(path)
    y = np.load(proposal.path / "candidate.npy", mmap_mode="r", allow_pickle=False)
    try:
        pair = worst_delta_pair(x, y, sr)
    except ValueError:
        return {"accepted": False, "status": "unmatchable"}
    if pair.a == pair.b:
        return {"accepted": False, "status": "identical_excerpts", "excerpt": pair.info}
    decision = critic.listen(track, pair)
    if decision.get("accepted"):
        (dest / "original.wav").write_bytes(pair.a)
        (dest / "candidate.wav").write_bytes(pair.b)
    return {**decision, "excerpt": pair.info}


def _edge(x, start):
    edge = x[:256] if start else x[-256:]
    return edge.astype(np.float64)


def album_attenuation(worst):
    """One shared gain. Keep enough margin for final PCM24 quantization."""
    if not np.isfinite(worst):
        raise ValueError("invalid album peak")
    return min(0., DELIVERY_TARGET - worst) if worst > CEILING - .0001 else 0.


def plan_album(tracks, *, allow_clean_trim=False):
    """Plan the one attenuation after all vetoes, including continuous intersample peaks."""
    # A veto can create a protected track after the wet-mix search. In that
    # case drop only candidates requiring shared attenuation. A quieter mix
    # would be a different signal from the one the critic actually checked.
    keep_gain = not allow_clean_trim and any(not t["qa"].data["accepted"] for t in tracks)
    reverted = []
    worst, previous, protected = -240., None, []
    for item in tracks:
        p = item["diagnosis"].data
        accepted = item["qa"].data["accepted"]
        if accepted:
            y = np.load(item["proposal"].path / "candidate.npy", mmap_mode="r", allow_pickle=False)
            meters = peaks.measure(y, p["sample_rate"], item["proposal"].data["pre_gain_tp"])
            if keep_gain and album_attenuation(max(meters.values())):
                accepted = False
                reverted.append(item["id"])
        if not accepted:
            y, _ = decode(item["source"])
            protected.append(item["id"])
            meters = peaks.measure(y, p["sample_rate"], p["tp_dbfs"])
        fmt = (p["sample_rate"], p["channels"])
        if previous is not None and previous[0] == fmt:
            worst = max(worst, edge_peak(previous[1], _edge(y, True)))
        worst = max(worst, *meters.values())
        previous = (fmt, _edge(y, False))
    gain = album_attenuation(worst)
    if protected and gain and not allow_clean_trim:
        raise ValueError("bit-exact retention conflicts with -1 dBTP, source retained. "
                         "Use --allow-clean-trim to authorize uniform attenuation")
    if gain < -24 or not np.isfinite(gain):
        raise ValueError("unsafe album attenuation")
    result = {"gain_db": gain, "pre_gain_tp": worst, "protected": protected,
              "peak_policy": peaks.POLICY}
    if reverted:
        result["reverted"] = reverted
    return result


def render(path, decision, candidate, plan, target):
    """Copy an unchanged FLAC, otherwise quantize once to lossless 24-bit delivery."""
    import shutil
    if not decision["accepted"] and plan["gain_db"] == 0. and path.suffix.lower() == ".flac":
        shutil.copyfile(path, target)
        return
    x, sr = decode(path)
    y = np.load(candidate / "candidate.npy", mmap_mode="r") if decision["accepted"] else x
    write_flac24(target, y.astype(np.float64) * 10**(plan["gain_db"]/20), sr)


def verify(path, delivered, diagnosis, decision, candidate, plan):
    """Measure *tagged* delivery. Check samples, loudness, channel order and true peak."""
    source, rate = decode(path)
    actual, sr = decode(delivered)
    if sr != rate or actual.shape != source.shape:
        raise ValueError("delivered format mismatch")
    changed = decision["accepted"]
    chosen = np.load(candidate / "candidate.npy", mmap_mode="r") if changed else source
    gain = 10**(plan["gain_db"]/20)
    error = float(np.max(abs(actual - chosen.astype(np.float64)*gain)))
    identical = bool(np.array_equal(source, actual))
    if error > LSB or (not changed and gain == 1 and not identical):
        raise ValueError("delivery changed protected PCM or added unexpected samples")
    meters = peaks.measure(actual, sr, true_peak_dbfs(actual, sr))
    tp = max(meters.values())
    if tp > CEILING or abs(actual).max() >= 1:
        raise ValueError("decoded true peak exceeds ceiling")
    issues, metrics = _limits(source, actual / gain, sr, diagnosis, preserve_gain=False)
    if issues:
        raise ValueError(f"encoded QC failed {issues}")
    level, before = integrated_lufs(actual, sr), diagnosis["lufs_i"]
    if before is not None and level is None:
        raise ValueError("encoded audio fell below the loudness gate")
    shift = level - before - plan["gain_db"] if before is not None else metrics["change_lu"]
    dynamics = dynamics_metrics(actual, sr)
    if not np.isfinite(dynamics["dr"]):
        dynamics["dr"] = None
    return {"tp_dbtp": tp, "peak_meters": meters, "max_error": error, "bit_exact_pcm": identical, **dynamics,
            "correlation": metrics["correlation"], "loudness_change_lu": shift,
            "lufs": level, "frames": len(actual), "rate": sr,
            "channels": actual.shape[1]}


def verify_boundaries(tracks, paths, plan):
    """Measure adjacent decoded seams, including the gain-compensated first difference."""
    previous, boundaries = None, []
    gain = 10**(plan["gain_db"]/20)
    for item, path in zip(tracks, paths, strict=True):
        src, _ = decode(item["source"])
        dst, rate = decode(path)
        fmt = (rate, dst.shape[1])
        if previous:
            before, source_tail, output_tail = previous
            if before != fmt:
                raise ValueError("gapless delivery requires a common sample rate and channel count")
            original = src[0] - source_tail[-1]
            emitted = dst[0] - output_tail[-1]
            change = float(np.max(abs(emitted - gain*original)))
            tp = edge_peak(output_tail, _edge(dst, True))
            # Reject changed derivatives across the 16 protected samples on each
            # side as well as at the join. A single bad sample can hide behind
            # an otherwise identical crossing step.
            original_join = np.concatenate((source_tail[-16:], src[:16]))
            delivered_join = np.concatenate((output_tail[-16:], dst[:16]))
            residual = delivered_join - gain * original_join
            slope_error = float(np.max(abs(np.diff(residual, axis=0)), initial=0.))
            curvature_error = float(np.max(abs(np.diff(residual, n=2, axis=0)), initial=0.))
            click = change > 3*LSB or slope_error > 3*LSB or curvature_error > 5*LSB
            if click or tp > CEILING:
                raise ValueError(f"boundary gate failed before {item['id']}")
            boundaries.append({"before": item["id"], "derivative_error": change, "tp_dbtp": tp,
                               "new_click": click, "slope_error": slope_error,
                               "curvature_error": curvature_error,
                               "source_step": float(np.max(abs(original))),
                               "delivered_step": float(np.max(abs(emitted)))})
        previous = (fmt, _edge(src, False), _edge(dst, False))
    return boundaries
