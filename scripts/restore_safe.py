#!/usr/bin/env python3
"""Restore mono/stereo FLAC with strict decode and encoded QC."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rnext import features as F
from rnext.dsp import limit
from rnext.dsp.repair import (
    DECLIP_ENGINES,
    finalize_declip_candidate,
    propose_declip_candidate,
    select_restoration,
)
from rnext.dsp.selection import compare, measure, output_violations
from rnext.dsp.selection import release_target as compute_release_target
from rnext.dsp.stereo_safety import evaluate_gapless_boundary, plan_album_headroom

# One QC contract for the whole delivery path: the defective Preserve branch
# repairs under -1 dBTP; the dynamics branch keeps its material ceilings.
# The same limit and the same 4x polyphase true-peak measurer apply to the
# in-memory candidate, the decoded encode output and the loudness pass.
PRESERVE_CEILING_DBFS = -1.0
TP_TOLERANCE_DB = 0.05
LOUDNESS_TOLERANCE_LU = 0.2


def _effective_ceiling(report):
    """Effective output TP ceiling in dBFS, derived once from the profile."""
    if report.get("mode") == "declip":
        return PRESERVE_CEILING_DBFS
    plan = report.get("plan") or {}
    ceiling = plan.get("tp_ceiling")
    return PRESERVE_CEILING_DBFS if ceiling is None else float(ceiling)


def _tmp_path(dest):
    return dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"


def _encode_to(y, sr, path):
    """Encode to `path` (a staging name); the caller commits via os.replace."""
    # restore_one initializes its CLI state directory on import. Decoding or
    # inspecting a batch shouldn't require that directory to be writable.
    from scripts.restore_one import encode_flac

    wav_tmp = path.parent / f"__tmp_{uuid.uuid4().hex}.wav"
    try:
        rng = np.random.default_rng(0xC0FFEE)
        dith = rng.random(y.shape) + rng.random(y.shape) - 1.0
        yq = np.clip(np.round(y * 8388608.0 + dith), -8388608, 8388607).astype(np.int32)
        encode_flac(yq, sr, path, wav_tmp, bits=24)
    finally:
        wav_tmp.unlink(missing_ok=True)


def _copy_atomic(source, dest):
    """Byte-for-byte fallback copy via unique temp and atomic commit."""
    tmp = _tmp_path(dest)
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _encoded_qc(x, y, staged, report, source_sr, ceiling):
    decoded, out_sr = F.decode_f32(str(staged), strict=True, channels=None)
    encoded = measure(decoded, out_sr)
    if report.get("mode") == "declip":
        # Repair may legitimately change source-relative spectrum/DR. Verify
        # that encoding preserved the accepted waveform, not those proxies.
        errors = []
        if decoded.shape != y.shape:
            errors.append("sample_count_or_channels_changed")
        elif float(np.max(np.abs(decoded - y))) > 2. / 8388608:
            errors.append("encoded_waveform_differs_from_accepted_repair")
        if encoded["tp_dbfs"] > ceiling + TP_TOLERANCE_DB or encoded["clip_samples"]:
            errors.append("encoded_peak_or_clipping_failure")
    else:
        errors = output_violations(x, decoded, out_sr, report["orig"], encoded,
                                   tp_ceiling=ceiling)
    if out_sr != source_sr:
        errors.append("sample_rate_changed")
    return encoded, errors


def _integrated_lufs(path):
    try:
        return F.lufs(str(path), timeout=600)["lufs"]
    except subprocess.TimeoutExpired:
        return None


def _loudness_pass(x, y, staged, report, sr, ceiling):
    """Opt-in release loudness: gain under the same effective ceiling, re-encode
    on the staging file, then report what was actually achieved. Never adds
    gain above the TP ceiling and never hides an unreached target behind a
    valid FLAC."""
    loud = {"requested_lufs": float(report["loudness_target"]),
            "tolerance_lu": LOUDNESS_TOLERANCE_LU,
            "tp_ceiling_dbfs": ceiling}
    report["loudness"] = loud
    lufs = _integrated_lufs(staged)
    if lufs is None:
        loud.update(result="not_measured",
                    reason="lufs_unmeasurable_on_encoded_candidate")
        return y
    loud["pre_gain_lufs"] = lufs
    delta = float(report["loudness_target"]) - lufs
    loud["requested_gain_db"] = round(delta, 2)
    # Total delivered gain = this pass + the gain the repair already applied
    # (the declip branch attenuates for headroom by construction).
    repair_gain = float((report.get("repair") or {}).get("output_gain_db") or 0.0)
    if abs(delta) <= LOUDNESS_TOLERANCE_LU:
        loud.update(result="met", applied_gain_db=0.0, achieved_lufs=lufs,
                    total_applied_gain_db=round(repair_gain, 2))
        return y
    y2 = limit.limit_track((y * 10 ** (delta / 20.)).astype(np.float32), sr,
                           ceiling_db=ceiling)
    staged2 = _tmp_path(staged.with_name(staged.name + ".loud"))
    try:
        _encode_to(y2, sr, staged2)
        encoded, errors = _encoded_qc(x, y2, staged2, report, sr, ceiling)
        report["encoded_metrics"] = encoded
        if errors:
            raise ValueError("loudness pass violated output constraints: "
                             + ", ".join(errors))
        achieved = _integrated_lufs(staged2)
        if achieved is None:
            loud.update(result="not_measured",
                        reason="lufs_unmeasurable_after_gain")
            return y
        applied = round(achieved - lufs, 2)
        loud.update(achieved_lufs=achieved, applied_gain_db=applied,
                    total_applied_gain_db=round(applied + repair_gain, 2))
        if abs(achieved - float(report["loudness_target"])) <= LOUDNESS_TOLERANCE_LU:
            loud["result"] = "met"
        elif delta > 0 and applied < delta - LOUDNESS_TOLERANCE_LU:
            loud.update(result="limited_by_peak",
                        reason=(f"true-peak ceiling {ceiling} dBTP admits "
                                f"{applied} dB of {round(delta, 2)} dB requested"))
        else:
            loud.update(result="not_met",
                        reason=(f"applied gain {applied} dB was not limited by "
                                f"the peak ceiling yet achieved {achieved} LUFS, "
                                f"outside ±{LOUDNESS_TOLERANCE_LU} LU of the target"))
        os.replace(staged2, staged)
    finally:
        staged2.unlink(missing_ok=True)
    return y2


def _reject_candidate(report, reason=None):
    if reason:
        report["violations"] += [reason] if isinstance(reason, str) else reason
    report["status"] = "qc_fallback_original"
    report["restoration_state"] = "encoded_candidate_rejected"
    report["needs_review"] = True
    report["rest"] = report["orig"]
    report["comparison"] = compare(report["orig"], report["orig"],
                                   report["plan"]["target"])


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _deliver_track(source, dest, x, sr, info, source_sha256, y, report,
                   loudness_target=None):
    """Run the single delivery QC contract, atomic commit, and output hashing."""
    ceiling = _effective_ceiling(report)
    report["delivery_qc"] = {"tp_ceiling_dbfs": ceiling,
                             "tp_tolerance_db": TP_TOLERANCE_DB,
                             "tp_measurer": "polyphase_4x"}
    # Everything lands on a unique staging name first; `dest` is committed by a
    # single os.replace only after encode, decode-back QC and the loudness pass
    # have all succeeded — an interrupted run can never leave an unverified
    # candidate at the output path.
    staged = _tmp_path(dest)
    try:
        if report["status"] == "processed_candidate":
            _encode_to(y, sr, staged)
            encoded, errors = _encoded_qc(x, y, staged, report, sr, ceiling)
            report["encoded_metrics"] = encoded
            if errors:
                report["rejected_candidate_metrics"] = report.pop("encoded_metrics")
                _reject_candidate(report, errors)
            elif loudness_target is not None:
                report["loudness_target"] = loudness_target
                try:
                    y = _loudness_pass(x, y, staged, report, sr, ceiling)
                except ValueError as exc:
                    rejected = report.pop("encoded_metrics", None)
                    if rejected is not None:
                        report["rejected_candidate_metrics"] = rejected
                    _reject_candidate(report, str(exc))
        if report["status"] == "processed_candidate":
            os.replace(staged, dest)
        else:
            _copy_atomic(source, dest)
    finally:
        staged.unlink(missing_ok=True)
    # delivery_qc describes the file actually handed over — measured on the
    # committed output, never on a rejected attempt.
    delivered, dsr = F.decode_f32(str(dest), strict=True, channels=None)
    delivered_metrics = measure(delivered, dsr)
    output_sha256 = _sha256(dest)
    report["delivery_qc"].update(
        delivered_tp_dbfs=delivered_metrics["tp_dbfs"],
        delivered_clip_samples=delivered_metrics["clip_samples"],
        delivered_dr=delivered_metrics["dr"],
        delivered_sha256=output_sha256)
    if (report["status"] != "processed_candidate"
            and report["orig"]["tp_dbfs"] > ceiling + TP_TOLERANCE_DB):
        report["delivery_qc"]["source_exceeds_ceiling"] = True
    # restoration_evidence records the attempt itself: what was tried, why it
    # was kept or rejected — separate from the delivered-file facts above.
    evidence = {"mode": report.get("mode"), "chosen": report.get("chosen"),
                "restoration_state": report.get("restoration_state"),
                "reason": report.get("reason"),
                "violations": list(report.get("violations", [])),
                "repair": report.get("repair"),
                "rejected_candidate_metrics":
                    report.get("rejected_candidate_metrics")}
    report["restoration_evidence"] = {k: v for k, v in evidence.items()
                                    if v is not None}
    # The output is accepted only together with this report: hash the committed
    # file so a stale/orphan artifact can never pass as the verified result.
    report.update(source=str(source.resolve()), output=str(dest.resolve()),
                  source_sha256=source_sha256,
                  output_sha256=output_sha256,
                  source_format=info, provenance="not_verified_by_container",
                  output_claim="candidate enhancement; listening evaluation pending")
    if _sha256(source) != source_sha256:
        report["source_mutated_during_run"] = True
        raise ValueError("source hash changed during processing")
    return report


def _read_source(source):
    info = F.ffprobe_audio(str(source))
    if info["ch"] not in (1, 2):
        raise ValueError("mono/stereo input required; multichannel conversion must be explicit")
    source_sha256 = _sha256(source)
    x, sr = F.decode_f32(str(source), strict=True, channels=None)
    if abs(len(x) / sr - info["dur"]) > max(1e-5, 2 / sr):
        raise ValueError("decoded duration differs from container")
    return info, source_sha256, x, sr


def restore_track(source, dest, mode="auto", clip_threshold=None, release_target=None,
                  loudness_target=None, declip_engine="aspade_v2", album_gain_db=None):
    info, source_sha256, x, sr = _read_source(source)
    y, report = select_restoration(x, sr, mode=mode, bits=info["bps"] or 24,
                                   clip_threshold=clip_threshold, release_target=release_target,
                                   declip_engine=declip_engine, album_gain_db=album_gain_db)
    if release_target is not None:
        report["release_target"] = release_target
    return _deliver_track(source, dest, x, sr, info, source_sha256, y, report,
                          loudness_target=loudness_target)


# Historical single-track API used by callers outside the CLI.
process = restore_track


def _map_tracks(job, files, workers):
    """Yield in input order; only the parent publishes the cumulative report."""
    if workers == 1 or len(files) == 1:
        yield from map(job, files)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(files))) as pool:
            yield from pool.map(job, files)


def _prepare_declip(source, *, clip_threshold, declip_engine):
    try:
        info, source_sha256, x, sr = _read_source(source)
        repaired, mask, prop = propose_declip_candidate(
            x, sr, bits=info["bps"] or 24, clip_threshold=clip_threshold,
            declip_engine=declip_engine)
        return {"source": source, "info": info, "source_sha256": source_sha256,
                "x": x, "sr": sr, "repaired": repaired, "mask": mask,
                "proposal": prop, "error": None}
    except Exception as exc:  # record an individual track failure and continue the album
        return {"source": source, "error": str(exc)}


def _append_report(out, rows, source, row):
    rows.append(row)
    tmp = _tmp_path(out / "report.json")
    tmp.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(out / "report.json")
    print(f"{source.name}: {row['status']}", flush=True)


def _process_album_declip(files, out, *, clip_threshold, declip_engine, workers):
    """Two-pass Preserve album declip with unified attenuation-only headroom.

    Pass 1 computes pre-gain declip proposals per track. `plan_album_headroom`
    decides whether a single unified album gain is compatible with immutable
    kept tracks; if mixed, kept tracks stay byte-for-byte unchanged and the
    album is explicitly flagged `needs_review=True`, `auto_album_delivery=False`.
    Pass 2 delivers each track via the identical atomic FLAC + QC contract and
    verifies adjacent gapless track boundaries jointly.
    """
    prepare = partial(_prepare_declip, clip_threshold=clip_threshold, declip_engine=declip_engine)
    staged_items = list(_map_tracks(prepare, files, workers))
    proposals = []
    for item in staged_items:
        prop = item.get("proposal", {})
        proposals.append({"track_id": item["source"].name, "status": prop.get("status", "error"),
                          "pre_gain_tp_dbfs": prop.get("pre_gain_tp_dbfs")})

    plan = plan_album_headroom(proposals, ceiling_db=PRESERVE_CEILING_DBFS)
    rows = []
    for item in staged_items:
        source = item["source"]
        if item["error"] is not None:
            row = {"source": str(source), "status": "error", "error": item["error"]}
        else:
            try:
                tid = source.name
                prop = item["proposal"]
                gain_db = plan["per_track_gain_db"].get(tid, 0.0)
                if plan["policy"] == "rejected_excessive_album_attenuation":
                    prop = {**prop, "status": "qc_fallback_original",
                            "reason": plan["reason"]}
                    y, report = finalize_declip_candidate(
                        item["x"], item["repaired"], item["mask"], prop, item["sr"])
                else:
                    use_gain = gain_db if prop["status"] == "processed_candidate" else None
                    y, report = finalize_declip_candidate(
                        item["x"], item["repaired"], item["mask"], prop, item["sr"],
                        album_gain_db=use_gain, ceiling_db=PRESERVE_CEILING_DBFS)
                if plan["needs_review"]:
                    report["needs_review"] = True
                report["album_headroom"] = {
                    "policy": plan["policy"],
                    "compatible": plan["compatible"],
                    "auto_album_delivery": plan["auto_album_delivery"],
                    "album_gain_db": plan["album_gain_db"],
                    "applied_track_gain_db": float(gain_db),
                    "max_relative_level_shift_db": plan["max_relative_level_shift_db"],
                    "reason": plan["reason"],
                }
                row = _deliver_track(source, out / source.name, item["x"], item["sr"],
                                     item["info"], item["source_sha256"], y, report)
            except Exception as exc:  # noqa: BLE001 — per-track error recorded in batch report
                row = {"source": str(source), "status": "error", "error": str(exc)}
        _append_report(out, rows, source, row)

    # Joint gapless boundary verification on consecutive delivered stereo tracks.
    boundaries = []
    for i in range(len(staged_items) - 1):
        a, b = staged_items[i], staged_items[i + 1]
        if a["error"] is not None or b["error"] is not None:
            continue
        if a["sr"] != b["sr"] or a["info"]["ch"] != 2 or b["info"]["ch"] != 2:
            continue
        dest_a, dest_b = out / a["source"].name, out / b["source"].name
        if not (dest_a.exists() and dest_b.exists()):
            continue
        da, sr_a = F.decode_f32(str(dest_a), strict=True, channels=None)
        db, sr_b = F.decode_f32(str(dest_b), strict=True, channels=None)
        if sr_a == sr_b == a["sr"] and da.shape == a["x"].shape and db.shape == b["x"].shape:
            res = evaluate_gapless_boundary(
                a["x"], b["x"], da, db, a["sr"],
                mask_a=a["mask"], mask_b=b["mask"],
            )
            boundaries.append({
                "from_track": a["source"].name,
                "to_track": b["source"].name,
                **res,
            })

    album_safety = {
        "schema": "album-safety/v1",
        "declip_engine": declip_engine,
        "headroom_plan": plan,
        "gapless_boundaries": boundaries,
        "all_boundaries_passed": all(b["passed"] for b in boundaries),
    }
    tmp_as = _tmp_path(out / "album_safety.json")
    tmp_as.write_text(json.dumps(album_safety, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp_as.replace(out / "album_safety.json")
    return rows


def _restore_album_track(source, *, out, **options):
    try:
        return restore_track(source, out / source.name, **options)
    except Exception as exc:  # record per-track errors without aborting the batch
        return {"source": str(source), "status": "error", "error": str(exc)}


def _prepare_cascade_file(source, *, scratch, recipe):
    from rnext.dsp.cascade_v3 import prepare_track

    info, digest, x, sr = _read_source(source)
    y, row = prepare_track(source.name, x, sr, recipe, bits=info['bps'] or 24)
    # Keep the album barrier on disk: workers return metrics, not whole tracks.
    np.save(scratch / (source.name + '.npy'), y, allow_pickle=False)
    row.update(source=str(source.resolve()), source_format=info, source_sha256=digest)
    return row


def _process_album_cascade(files, out, recipe, workers):
    from rnext.dsp.cascade_v3 import album_plan, finish_track, verify_output

    recipe.check_tracks(p.name for p in files)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)
        job = partial(_prepare_cascade_file, scratch=scratch, recipe=recipe)
        rows = dict(zip((p.name for p in files), _map_tracks(job, files, workers)))
        plan = album_plan(rows, recipe)
        for source in files:
            row = rows[source.name]
            sr = row['source_format']['sr']
            spool = scratch / (source.name + '.npy')
            pre_gain = np.load(spool, mmap_mode='r', allow_pickle=False)
            y = finish_track(pre_gain, sr, row, plan)
            del pre_gain
            spool.unlink()
            staged = scratch / source.name
            if row['mode'] == 'clean_passthrough' and plan['album_gain_db'] == 0.:
                shutil.copyfile(source, staged)
                row['status'] = 'kept_original'
            else:
                _encode_to(y, sr, staged)
                row['status'] = 'processed_candidate'
            decoded, rate = F.decode_f32(str(staged), strict=True, channels=None)
            decoded = decoded.astype(np.float64)
            if rate != sr or decoded.shape != y.shape or np.max(abs(decoded-y)) > 2./8388608:
                raise ValueError(f'{source.name}: encoded waveform differs from accepted candidate')
            row['delivery_qc'] = verify_output(decoded, rate, row, plan['ceiling_dbtp'])
            row.update(album_headroom=plan, output=str((out/source.name).resolve()),
                       output_sha256=_sha256(staged), cascade_version=3)
            if _sha256(source) != row['source_sha256']:
                raise ValueError(f'{source.name}: source hash changed during processing')
        # Do not publish any track until the whole release passes decode-back QC.
        (scratch / 'recipe.json').write_text(recipe.to_json() + '\n', encoding='utf-8')
        result = []
        for source in files:
            os.replace(scratch / source.name, out / source.name)
            _append_report(out, result, source, rows[source.name])
        os.replace(scratch / 'recipe.json', out / 'recipe.json')
        return result


def restore_album(src, out, *, mode="auto", clip_threshold=None, loudness_target=None,
                  declip_engine="aspade_v2", album_headroom=False, workers: int | None = None,
                  cascade_v3=False, recipe=None):
    """Restore one FLAC or a directory of tracks; return rows in filename order."""
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("--workers must be at least 1")
    src, out = Path(src), Path(out)
    files = [src] if src.is_file() else sorted(src.glob("*.flac"))
    if not files or any(p.suffix.lower() != ".flac" for p in files):
        raise ValueError("provide a FLAC file or a directory containing FLAC tracks")
    if cascade_v3:
        from rnext.dsp.cascade_v3 import Recipe

        if mode != 'auto' or album_headroom or clip_threshold is not None or loudness_target is not None:
            raise ValueError('--cascade-v3 uses recipe settings, not legacy processing options')
        if recipe is None:
            recipe = Recipe(declip_engine=declip_engine)
        else:
            if declip_engine != 'aspade_v2':
                raise ValueError('choose declip_engine in the recipe, not on the command line')
            try:
                recipe = Recipe.from_json(Path(recipe).read_text(encoding='utf-8'))
            except OSError as exc:
                raise ValueError(f'cannot read recipe: {exc}') from exc
    elif recipe is not None:
        raise ValueError('--recipe requires --cascade-v3')
    elif declip_engine not in DECLIP_ENGINES:
        raise ValueError(f'unknown legacy declip engine: {declip_engine}')
    if album_headroom:
        if mode != "declip":
            raise ValueError("--album-headroom requires --mode declip")
        if len(files) < 2:
            raise ValueError("--album-headroom requires a directory with at least 2 FLAC tracks")
        if loudness_target is not None:
            raise ValueError(
                "--album-headroom cannot be combined with --loudness-target "
                "(per-track loudness pass overrides unified album headroom)"
            )
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output must be an empty directory")

    if cascade_v3:
        return _process_album_cascade(files, out, recipe, workers)
    if album_headroom:
        return _process_album_declip(files, out, clip_threshold=clip_threshold,
                                     declip_engine=declip_engine, workers=workers)

    # Release-level dynamics prior: the least-compressed third carries the
    # release's own ceiling. Advisory only — a file that cannot be decoded
    # here fails loudly again in its own per-track run.
    release_target = None
    if len(files) > 1:
        measures = []
        for source in files:
            try:
                sx, ssr = F.decode_f32(str(source), strict=True, channels=None)
                measures.append(measure(sx, ssr))
            except Exception as exc:  # noqa: BLE001 — the per-track run reports it
                print(f"release stats skip {source.name}: {exc}", flush=True)
        release_target = compute_release_target(measures)
        print(f"release target: {release_target}", flush=True)

    job = partial(_restore_album_track, out=out, mode=mode, clip_threshold=clip_threshold,
                  release_target=release_target, loudness_target=loudness_target,
                  declip_engine=declip_engine)
    rows = []
    for source, row in zip(files, _map_tracks(job, files, workers)):
        _append_report(out, rows, source, row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("auto", "dynamics", "declip"), default="auto")
    ap.add_argument("--cascade-v3", action="store_true",
                    help="profile, declip, expand and anchor under one album TP ceiling")
    ap.add_argument("--recipe", metavar="PATH.json", help="v3 album recipe with optional overrides keyed by filename")
    ap.add_argument("--declip-engine", choices=(*DECLIP_ENGINES, 'sspew'), default="aspade_v2",
                    help="hard-declipping engine (default: %(default)s)")
    ap.add_argument("--workers", type=int, help="parallel tracks (default: CPU count capped at 8)")
    ap.add_argument("--album-headroom", action="store_true",
                    help="coordinate attenuation-only unified album gain and joint gapless checks in declip mode")
    ap.add_argument("--clip-threshold", type=float, help="explicit symmetric hard-clip level in PCM units")
    ap.add_argument("--loudness-target", type=float, default=None,
                    help="opt-in release loudness in LUFS: gain the accepted candidate "
                         "under the plan's true-peak ceiling and re-run the full encoded QC")
    args = ap.parse_args()
    try:
        rows = restore_album(**vars(args))
    except ValueError as exc:
        ap.error(str(exc))
    return 1 if any(r["status"] == "error" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
