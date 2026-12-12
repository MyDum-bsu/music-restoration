"""Reconcile the small published score tables offline without distributing music."""
import csv
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from research.v4_fidelity import ARMS, METRICS, compare
from rnext.album.critic import INPUT_RATE, MODEL, OUTPUT_RATE, RESERVE_USD_MICRO
from rnext.album.gpu import MAX_CU_MICRO
from rnext.album.peaks import POLICY
from rnext.album.store import STAGES

DOCS = Path(__file__).resolve().parents[1] / "docs/validation"
EDITIONS = ("", "v4-extended/")


def _table(name):
    with (DOCS / name).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    keyed = {r["recording"]: r for r in rows}
    assert len(keyed) == len(rows)
    return keyed


def _document(name):
    return json.loads((DOCS / name).read_text(encoding="utf-8"))


def test_recovery_receipt_covers_every_step_twice_plus_the_public_rename():
    result = _document("v4-recovery.json")
    assert result["listening"] == "offline_mock" and not any(result["exposure_micro"].values())
    assert result["sqlite_integrity"] == "ok" and result["solver_blocks"] > 0
    assert result["source_unchanged"] and result["publication_unchanged"] and result["replay_identical"]
    assert result["attempts"] == result["checkpoints"] + 2*result["solver_blocks"] + 1
    coverage = result["kills_by_stage"]
    assert set(coverage) == set(STAGES)
    assert sum(coverage.values()) == result["kills"] == 2*result["checkpoints"] + 1
    assert all(coverage[s] >= 2 and coverage[s] % 2 == (s == STAGES[-1]) for s in STAGES)


def test_transcode_ablation_matches_the_pinned_originals_and_keeps_its_misses_visible():
    with (DOCS / "v4-transcodes.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    keys = {(r["recording"], r["original_hz"], r["bitrate_kbps"]) for r in rows}
    assert len(keys) == len(rows) == 196
    originals = {c["id"].removesuffix("_clean"): c["clean"]["sha256"]
                 for c in _document("declipping-corpus.json")["cases"] if c["split"] == "clean_control"}
    controls = [r for r in rows if r["bitrate_kbps"] == "0"]
    assert len(controls) == 122 and all(r["suspect"] == "False" for r in controls)
    assert {r["recording"]: r["file_sha256"] for r in controls if r["file_sha256"]} == originals
    for split, total, cutoff, previous in (("calibration", 9, 5, 9), ("holdout", 21, 12, 21),
                                          ("synthetic", 20, 10, 17), ("low_band", 24, 4, 4)):
        transcodes = [r for r in rows if r["split"] == split and r["bitrate_kbps"] != "0"]
        assert len(transcodes) == total
        assert sum(r["cutoff_only"] == "True" for r in transcodes) == cutoff
        assert sum(r["margin_1khz"] == "True" for r in transcodes) == previous
        assert all(r["suspect"] == "True" for r in transcodes)
        for r in transcodes:
            assert r["rate"] == "96000" and len(r["file_sha256"]) == 64
            if r["cutoff_only"] != r["suspect"]:
                assert r["reason"] == "resampling_image" and r["prior_rate_hz"] == r["original_hz"]
                assert float(r["coherent_width_hz"]) >= 400


@pytest.mark.parametrize("edition", EDITIONS)
def test_solver_and_tagged_results_reconcile_with_the_same_reference_set(edition):
    solver = _table("v4-cases.csv")
    final = _table(edition + "v4-album-cases.csv")
    corpus = {c["id"]: c["split"] for c in _document("declipping-corpus.json")["cases"]}
    assert {k: r["split"] for k, r in solver.items()} == corpus
    assert {k: r["split"] for k, r in final.items()} == corpus
    clean = [k for k in corpus if corpus[k] == "clean_control"]
    assert len(clean) == 10
    for k in clean:
        assert solver[k]["v4_status"] == "kept_original"
        assert final[k]["accepted"] == "False" and final[k]["pcm_identical"] == "True"
    for r in final.values():
        meters = [float(r[m]) for m in ("polyphase4_dbtp", "r128_upper_dbtp", "kaiser8_dbtp")]
        assert max(meters) == float(r["tp_dbtp"]) <= -1.
        assert float(r["ffmpeg_tp_dbtp"]) <= -1.
    measured = _document(edition + "v4-albums.json")
    proposed = _document("v4-summary.json")
    assert measured["listening"] == "offline_mock"
    assert sum(a["boundaries"] for a in measured["albums"].values()) == 36
    assert all(a["new_edge_clicks"] == 0 and a["arc_drift_lu"] <= .5
               for a in measured["albums"].values())
    for label, keys, n in (
        ("damaged", set(corpus) - set(clean), 30),
        ("original_seven", {rec + "_sdr15" for rec in _table("clipping-holdout.csv")}, 7),
        ("all_holdout_levels", {rec for rec, split in corpus.items() if split == "holdout"}, 21),
    ):
        assert len(keys) == n == measured[label]["n"]
        gains = {k: float(final[k]["delta_sdr_db"]) for k in keys}
        assert min(gains.values()) == pytest.approx(measured[label]["minimum_delta_sdr_db"])
        assert min(gains.values()) > 0
        assert median(gains.values()) == pytest.approx(measured[label]["median_delta_sdr_db"])
        for arm in ("baseline", "aspade", "SS_PEW"):
            refs = {k: float(solver[k][arm]) for k in keys}
            assert measured[label]["wins"][arm] == sum(gains[k] > refs[k] for k in keys)
            assert median(gains.values()) >= median(refs.values())
            if label in proposed["sets"]:
                actual = median(float(solver[k]["v4"]) for k in keys)
                scores = proposed["sets"][label]["median_delta_sdr_db"]
                assert actual == pytest.approx(scores["v4"])
                assert scores[arm] == pytest.approx(median(refs.values()))
                assert actual >= median(refs.values())


def test_extended_iterations_change_repairs_but_preserve_all_negative_controls():
    baseline, extended = [_table(path + "v4-album-cases.csv") for path in EDITIONS]
    assert baseline.keys() == extended.keys()
    paired = []
    for key, row in baseline.items():
        if row["split"] == "clean_control":
            assert row == extended[key]
        else:
            assert row["output_flac_sha256"] != extended[key]["output_flac_sha256"]
            paired.append(float(extended[key]["delta_sdr_db"]) - float(row["delta_sdr_db"]))
    assert len(paired) == 30 and min(paired) >= -.5 and median(paired) > 0


@pytest.mark.parametrize("edition", EDITIONS)
def test_stereo_evidence_is_separate_and_contains_real_negative_controls(edition):
    doc = _document(edition + "v4-stereo.json")
    assert doc["listening"] == "offline_mock"
    assert (doc["boundaries"], doc["new_edge_clicks"]) == (11, 0)
    assert doc["max_tp_dbtp"] <= -1. and doc["arc_drift_lu"] <= .5
    assert len(doc["tracks"]) == 12
    assert sum(t["damaged_samples"] == 0 for t in doc["tracks"]) == 4
    for track in doc["tracks"]:
        assert track["delivery_gates"] == {"passed": True, "violations": []}
        assert track["ffmpeg_tp_dbtp"] <= -1.
        assert max(track["peak_meters"].values()) <= doc["max_tp_dbtp"]
        change = track["lr_corr_candidate"] - track["lr_corr_degraded"]
        assert change >= -.02 and change == pytest.approx(track["delta_lr_correlation"])
        if track["damaged_samples"]:
            assert track["repaired"] and track["delta_sdr_db"] > 0.
        else:
            assert not track["repaired"] and track["pcm_identical"]


def test_fidelity_scores_allow_one_gain_but_detect_time_varying_error():
    rate = 44100
    t = np.arange(rate) / rate
    x = np.sin(2*np.pi*440*t)[:, None]
    assert max(compare(x, .25*x, rate).values()) < 1e-8
    modulated = (1 + .12*np.sin(2*np.pi*3*t))[:, None] * x
    assert min(compare(x, modulated, rate).values()) > .5
    with pytest.raises(ValueError, match="aligned"):
        compare(x, modulated[1:], rate)


@pytest.mark.parametrize("edition", EDITIONS)
def test_fidelity_table_covers_every_damaged_case_and_all_five_arms(edition):
    with (DOCS / edition / "v4-fidelity.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    keys = [(r["recording"], r["arm"]) for r in rows]
    assert len(set(keys)) == len(rows) == 150
    corpus = {r["recording"]: r["split"] for r in _table(edition + "v4-album-cases.csv").values()
              if r["delta_sdr_db"]}
    assert set(keys) == {(k, arm) for k in corpus for arm in ARMS}
    for row in rows:
        assert row["split"] == corpus[row["recording"]]
        assert all(0 < float(row[k]) < math.inf for k in METRICS)
    for metric in METRICS:
        by_arm = {a: {r["recording"]: float(r[metric]) for r in rows if r["arm"] == a} for a in ARMS}
        assert all(by_arm["delivery"][k] < by_arm["input"][k] for k in corpus)
        assert median(by_arm["delivery"].values()) < median(by_arm["baseline"].values())


def test_peak_stress_tests_reveal_real_meter_disagreement():
    sweep = _document("v4-peaks.json")
    assert sweep["policy"] == POLICY and sweep["n"] == 64
    before, after = sweep["before"], sweep["after"]
    assert 0 < before["over_ceiling_16x"] <= before["over_ceiling"] <= sweep["attenuated"]
    assert before["max_dbtp"]["polyphase4_dbtp"] < -1 < before["max_16x_dbtp"]
    assert after["over_ceiling"] == after["over_ceiling_16x"] == 0
    assert max(after["max_16x_dbtp"], *after["max_dbtp"].values()) <= -1


def test_live_validation_counts_only_returned_verdicts_and_bounds_authorizations():
    live = _document("v4-live.json")
    api = live["native"]
    assert api["model"] == MODEL and api["endpoint"] == "/v1/responses"
    cases = api["cases"]
    assert api["provider_usage_known"] and api["listening_verdicts"] == len(cases) == 3
    assert cases["unchanged"]["critic"]["verdict"] == "pass"
    assert cases["metallic"]["critic"]["verdict"] == "flag"
    assert "metallic_sheen" in cases["metallic"]["critic"]["defects"]
    assert cases["reconstructed"]["critic"]["verdict"] == "pass"
    assert api["reserved_usd_micro"] == len(cases) * RESERVE_USD_MICRO <= 500_000
    total = 0
    for case in cases.values():
        critic = case["critic"]
        assert critic["status"] == "native" and critic["model"] == MODEL
        assert critic["accepted"] == (critic["verdict"] == "pass" and not critic["defects"])
        assert critic["evidence"].strip() and critic["reservation_usd_micro"] == RESERVE_USD_MICRO
        usage = critic["usage"]
        cost = INPUT_RATE * usage["input_tokens"] + OUTPUT_RATE * usage["output_tokens"]
        assert 0 < cost == critic["usd_micro"] <= RESERVE_USD_MICRO
        total += cost
        a, b = case["excerpt"]["levels_db"]
        assert abs(a-b) <= .1 and case["excerpt"]["seconds"] <= 15
    assert api["estimated_usd_micro"] == total
    gpu = live["colab"]
    assert gpu["reserved_cu_micro"] <= MAX_CU_MICRO
    assert gpu["session_stopped"] and gpu["sessions_clean_after"] and gpu["clean_bit_exact"]


def test_cpu_neural_comparison_scores_the_output_selected_without_a_reference():
    with (DOCS / "v4-neural.csv").open(encoding="utf-8", newline="") as file:
        model = {r["control"]: r for r in csv.DictReader(file)}
    with (DOCS / "v4-selector.csv").open(encoding="utf-8", newline="") as file:
        decisions = list(csv.DictReader(file))
    assert model["clean"]["initial_identical"] == model["clean"]["revised_identical"] == "True"
    assert {r["control"] for r in decisions} == set(model) - {"clean"}
    assert len(decisions) == 9
    for result in decisions:
        row = model[result["control"]]
        assert result["neural_proxy_mse_ratio"] == row["revised_cpu_mse_ratio"]
        dsp = float(result["dsp_sdr_db"])
        selected = float(result["selected_sdr_db"])
        candidates = {"cpu": dsp, "neural": float(row["revised_cpu_sdr_db"])}
        assert selected == pytest.approx(candidates[result["selection"]], abs=1e-5)
        assert float(result["initial_sdr_db"]) == pytest.approx(
            candidates[result["initial_selection"]], abs=1e-5)
        assert selected >= dsp - 1e-5 and selected > float(row["input_sdr_db"])
