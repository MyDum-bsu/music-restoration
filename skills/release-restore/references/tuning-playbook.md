# v3: from cloud intake to a blind comparison

Run these commands from the repository root **on the worker**. The tuner is a local DSP command: stage the album first, rather than passing a `gdrive:` URI or torrent metadata as PCM. Keep originals and independent masters read-only. Use numbered, time-aligned tracks from the same recording, in flat `orig/` and optional `masters/<edition>/` directories. Split image+cue first. Keep a record of edition, source hash and ancestry; a FLAC of a lossy source is still lossy-derived.

## 1. Stage exactly one authorized source

Run `python3 scripts/doctor.py`; check `ffmpeg`, `ffprobe`, `flac`, free worker scratch (allow for the pre-gain float64 album plus inputs and outputs), and authenticated `rclone`. A torrent also needs `aria2c` or `transmission-cli`. Keep tracker credentials, torrent files and magnet URLs outside published runs.

```bash
set -eu
export ALBUM=Example
export MR_WORK_DIR="${MR_WORK_DIR:-$HOME/music-work}"
mkdir -p "$MR_WORK_DIR/runs"
export RUN=$(mktemp -d "$MR_WORK_DIR/runs/${ALBUM}.XXXXXXXX")
```

**Drive:** the default base is `gdrive:darkfactory-storage/music-restoration` (override with `MR_RCLONE_REMOTE`). Pull into fresh scratch and stage only the audio:

```bash
INTAKE=$(mktemp -d "$MR_WORK_DIR/intake.XXXXXXXX")
python3 scripts/drive_sync.py download "intake/$ALBUM" "$INTAKE" --execute
python3 - "$INTAKE" "$RUN" <<'PY'
from pathlib import Path
import sys
from rnext.cloud.torrent_intake import stage_folder
stage_folder(*map(Path, sys.argv[1:]))
PY
```

**Or `.torrent`:** instead of the Drive block, wait for a complete worker-local download. The intake helper normalizes a flat release or an unambiguous wrapper to the same layout:

```bash
python3 - /path/to/authorized.torrent "$RUN" <<'PY'
import sys
from pathlib import Path
from rnext.cloud.torrent_intake import intake_album
intake_album(sys.argv[1], Path(sys.argv[2]), kind='torrent')
PY
```

## 2. Tune, then verify the album

Use mono/stereo FLAC tracks (≤24 bits). For PCM WAV sources, keep `orig/` and use `scripts.cloud_restore_album.cascade_input(orig, fresh_scratch_path)` to produce losslessly adapted FLACs; pass its returned directory as `--src`. Do not mix discs or file formats and silently omit tracks.

```bash
python3 scripts/agent_tune.py --src "$RUN/orig" --out "$RUN/tuned" --workers 2 --rounds 3
```

`tuning.json` in `tuned/` records full-track profiles, preview offsets in native frames, each trial and the incumbent after each round. The lowest-DR track of each diagnosed class supplies its loudest 30 seconds (one-second hops; whole track if shorter). The seeds include a headroom-only control. Dynamics routes vary expansion strength; repair-only routes compare engines. Track overrides preserve minority diagnoses. Dynamic refinements try smaller steps around the winner; stop when the finite search budget is spent or no applicable mutation remains. A clean or repair-only release need not use every round.

**Interpret the gate before the score.** Every excerpt must pass the cascade shape/rate/true-peak checks, with no full-scale samples or >0.95 sample jumps, ≤0.8 dB relative spectral drift, ≤0.08 stereo drift (100-ms L/R correlation and side-energy fraction), and ≤2 dB pumping proxy (95th percentile change in relative 100-ms RMS gain on active adjacent blocks). Among eligible recipes, rank by mean `DR gain + 0.5 × crest gain − spectral drift − 4 × stereo drift − pumping`. Ties, worse scores and unsafe mutants keep the incumbent. These thresholds are engineering heuristics, not a perceptual model.

`best_recipe.json` is a cascade `Recipe`, not a metrics wrapper. `restored/` holds full native-rate, common-headroom 24-bit FLACs, **not** concatenated excerpts. Check the tracklist, every `restored/report.json` row, `delivery_qc`, `tuning_metrics`, source/output hashes and any `lossless_24bit_repack` status. Full-track failure publishes no tuned run; inspect the error rather than submitting previews or retrying over an accepted album. No score gain over passthrough is a valid negative result.

## 3. Multi-Master Arena and Blind ABX

Build a manifest pointing at the **tuned** deliverables. Use distinct master aliases (not `orig` or `tuned`). With no independent master, declare the source as a baseline, not another remaster.

```bash
python3 - <<'PY'
import json, os
from pathlib import Path
run = Path(os.environ['RUN'])
masters = {p.name: str(p.relative_to(run)) for p in sorted((run/'masters').glob('*/'))}
release = dict(release=os.environ['ALBUM'], candidates={'tuned': 'tuned/restored'})
if masters:
    release.update(orig='orig', masters=masters)
else:
    release.update(masters={'source_baseline': 'orig'})
(run/'manifest.json').write_text(json.dumps({'releases': [release]}, indent=2))
PY
python3 scripts/eval_vs_masters.py --manifest "$RUN/manifest.json" \
  --out-dir "$RUN/arena" --report "$RUN/arena/REPORT.md"
```

Read `arena/summary.json` and `arena/REPORT.md`. Account for missing or duplicate track numbers and edition mismatches; do not infer alignment from track numbers. Distances to other masters are descriptive. After confirming time alignment, make a tag-free, loudness-matched pack with a real randomized X (a copy of A or B) using the cloud pipeline's pack builder:

```bash
python3 - <<'PY'
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from scripts import eval_vs_masters as arena
from scripts.cloud_restore_album import blind_pack
run = Path(os.environ['RUN'])
_, (plan,) = arena.load_manifest(run/'manifest.json')
sides = plan['sides']
# Pairwise ABX: X must be tuned or the chosen reference. Select another
# master alias (or orig) for a separate trial in a fresh pack directory.
aliases = ['tuned', plan['masters'][0]]
indexes = {s: arena.index_side(sides[s], s, plan['release']) for s in aliases}
common = sorted(set.intersection(*(set(i) for i in indexes.values())))
if not common:
    raise SystemExit('No matched tracks; stop before listening')
items = sorted({common[0], common[len(common)//2], common[-1]})
with TemporaryDirectory(dir=run.parent) as tmp:
    blind_pack(indexes, items, run/'abx', Path(tmp))
PY
```

Give listeners **only `abx/`** (`pack.json` and anonymous audio). Keep `private/answer_key.json`, spectra, filenames and the manifest hidden. Ask “is X A or B?”, record answers before unblinding, and ask preference separately. With no listener, report **listening pending**. Do not claim better sound from a DR gain, Arena distance or a single correct identification.

## 4. Archive privately, verify, then release scratch

```bash
python3 scripts/drive_sync.py upload "$RUN" "runs/$(basename "$RUN")"             # dry run
python3 scripts/drive_sync.py upload "$RUN" "runs/$(basename "$RUN")" --execute
python3 scripts/drive_sync.py verify "$RUN" "runs/$(basename "$RUN")"
```

Use a fresh archive ID on every attempt. Keep the run (including the key) in **private** Drive; share the `abx/` subfolder separately. Do not remove worker scratch until verification succeeds and track counts, tuning decisions and listening status are recorded.

For an **untuned baseline** instead, `scripts/cloud_restore_album.py --gdrive-in "$ALBUM"` or `--torrent FILE` already stages, runs the default cascade, builds Arena/spectra/ABX and verifies its Drive upload. `--gpu-stem` adds a Colab comparison when authorized. That command does not select `best_recipe.json` or invoke the adaptive tuner.

## 5. Explicitly authorized Colab GPU workers

Run from the repository root **on the worker** with the existing `RUN`/`MR_WORK_DIR`. `--colab-auth auto` honors `MR_COLAB_AUTH`, then the cached OAuth token, then ADC. If OAuth is intended, a human provisions that cache once with `colab --auth oauth2 sessions`; never paste credentials into logs. `--min-cu` is a pre-allocation balance threshold, not a spend cap.

`PACK` is one single-component Drive benchmark ID under `benchmarks/<PACK>/`, whose tree has `crushed_orig/` and optional `clean_ref/` and/or `masters/<alias>/`:

```bash
export PACK=2026-11-27-audit  # replace with an authorized benchmark pack ID
export MIN_CU="${MIN_CU:-20}"
bench_gpu() {
  python3 scripts/colab_benchmark.py --gdrive-bench "$PACK" \
    --candidates ours_gpu_htdemucs ours_gpu_bs_roformer \
    --colab-auth auto --min-cu "$MIN_CU" "$@"
}
restore_gpu() { task=$1; shift; python3 scripts/colab_restore.py --input "$RUN/orig" --out-dir "$RUN/ours_gpu_$task" --task "$task" --timeout 21600 --colab-auth auto --min-cu "$MIN_CU" --drive-subpath "runs/$(basename "$RUN")/ours_gpu_$task" --emit-arena-manifest "$@"; }
```

Strict dry-run block (no VM allocation, Drive traffic, or candidate artifacts):

```bash
bench_gpu
restore_gpu neural_declip --iterations 12 --clip-threshold .985 --n-fft 2048 --dry-run
restore_gpu audiosr --dry-run
```

Live commands belong only in this separate fence, pasted solely after explicit authorization for Compute Unit spend and Drive traffic:

```bash
bench_gpu --execute
restore_gpu neural_declip --iterations 12 --clip-threshold .985 --n-fft 2048
restore_gpu audiosr
```

The first AudioSR VM run may download a uv-managed Python 3.11, CUDA torch wheels and model dependencies into VM scratch; budget that setup overhead honestly. These optional dependencies stay off the host CLI, and this Python/CUDA sandbox path has not been live-verified here.

Inspect `worker_report.json` for per-track QC, hashes and the album plan/headroom. `sessions_clean_after` and `cu_before`/`cu_after`/`cu_delta` are manifest/result fields, not worker-report fields. `--drive-subpath` already runs `rclone check --one-way` for each copied artifact and requires positive matches; do not substitute a whole-directory check. Confirm teardown with:

```bash
python3 scripts/colab_restore.py --check-sessions --colab-auth auto
```

The emitted manifest can be evaluated directly while its relative paths resolve:

```bash
python3 scripts/eval_vs_masters.py --manifest "$RUN/ours_gpu_neural_declip/manifest.json" \
  --out-dir "$RUN/arena-gpu" --report "$RUN/arena-gpu/REPORT.md"
```

Neural declip preserves the native source grid; AudioSR delivers independent channels on its native 48 kHz grid. Passing decode/hash/QC gates and Arena execution is reproducibility evidence only, not an empirical quality claim.
