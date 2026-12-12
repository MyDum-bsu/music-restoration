# music-restoration

Agent skills and CLI tools for sourcing, measuring, restoring and delivering a
music library. The v4 workflow ranks editions, restores diagnosed defects,
checks decoded FLACs, embeds metadata and publishes a verified release.

## Add an album

After setup, run `mr doctor` on a new worker. Add an album from the configured
inbox or private Drive intake with one command.

```bash
mr add-album "Artist - Album"
```

This uses CPU restoration, native excerpt checks with a $2 per-job limit,
local delivery and the configured 30 TB `gdrive:` remote. For local testing
use `./mr add-album "Artist - Album" --source ./input --offline --out ./release`.
Offline listening is a mock. Use `mr status` and `mr resume JOB` after interruption.
The [add-album skill](skills/add-album/SKILL.md) explains GPU, tracker and phone
options. The [cutover report](docs/MR_V4_CUTOVER.md) gives the measured results,
limits and reproduction steps.

## See the processing

A report for **“Lift Somebody Up”**: the source in copper, processed output in
gold. Waveform, spectrograms, average spectrum and local dynamics share one page.

![Lift Somebody Up: original and processed waveform, spectra and local dynamics](docs/spectra/10_Lift_Somebody_Up.png)

The animation flips between the original and processed spectrograms:

![Animated original and processed spectrogram comparison](docs/spectra/10_Lift_Somebody_Up.gif)

Both spectrograms use the same color scale. This is a saved dynamics-processing
example; the current safe runner evaluates each track and may retain its source.

## Manual v3 cloud workflow

Run on a cloud worker with authenticated `rclone`. Stage numbered FLACs from
`gdrive:darkfactory-storage/music-restoration/intake/<album>` or a completed,
authorized `.torrent` into a fresh `$RUN/orig/`; put independent, time-aligned
editions under `$RUN/masters/<alias>/`. Then tune the album:

```bash
python3 scripts/agent_tune.py --src "$RUN/orig" --out "$RUN/tuned" --workers 2 --rounds 3
```

Inspect `tuned/tuning.json` (climax trials and rollbacks), `best_recipe.json`
and the full 24-bit FLACs and encoded QC in `tuned/restored/`. Compare that
candidate in the Multi-Master Arena, then make a level-matched Blind ABX pack.
Share only anonymous listening files, not the answer key. Archive and verify
the run on private Drive before clearing worker scratch. The
**[v3 tuning playbook](skills/release-restore/references/tuning-playbook.md)**
has the intake, Arena manifest, ABX and verified-upload commands for both routes.
`cloud_restore_album.py` provides an untuned cloud baseline; `restore_safe.py`
remains the conservative local alternative.

![Music restoration pipeline](docs/assets/restoration-pipeline.png)

[How it works and scientific sources — русский разбор](docs/restoration-method-ru.md)
· [Validation and reproduction](docs/validation/README.md)
· [Setup](docs/setup.md)

## What is established

- The final controlled matrix improved gain-aligned reconstruction on 30
  hard-clipped cases: ten recordings at three degradation levels. All ten clean
  controls were retained unchanged. These are artificial hard-clipping tests,
  not 30 independent recordings or listener preferences.
- On the first seven-recording holdout, the frozen sparse prototype improved
  reconstruction but remained behind precomputed A-SPADE and SS-PEW results.
  The independent v4 solver improved the median over both references on
  the same seven cases. See the [paired results](docs/validation/v4-summary.json).
- Better DR or closer summary metrics do not prove better sound. Superiority
  to human remasters is not established by current listening data.
- A FLAC container does not establish lossless ancestry. MP3-derived audio
  stays lossy-derived after processing or conversion to FLAC.

## Quick start

```bash
git clone https://github.com/MyDum-bsu/music-restoration.git
cd music-restoration
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
./install.sh
mr doctor
```

Python 3.10+ and external audio tools are required. The installer prints package
commands for missing tools, links skills into `~/.agents/skills` and creates a
local workspace config. `mr doctor` exits 1 for a failed required check.
Optional services appear separately. Tracker and phone credentials are needed
only for their stages. See [setup](docs/setup.md) and
the skill's local-input guidance.

Symlink installations receive the changed skill when the repository updates.
Copy installations need `./install.sh --copy` again. Preserve locally edited
skill copies before replacing them.

## Local alternative: restore and inspect

```bash
python3 scripts/audio_measure.py "album/"
python3 scripts/restore_safe.py --src "album/" --out "out/album-candidate"
```

Input is a FLAC track or directory of FLAC tracks; output must be empty. Native
mono/stereo channels and sample rate are preserved. Processed candidates are
encoded as 24-bit FLAC, strictly decoded and checked again. Greater storage bit
depth does not create source information. Other formats can first be decoded
to FLAC with their provenance recorded; multichannel conversion is explicit.

Read **every entry** in `report.json`:

| Status | Meaning |
|---|---|
| `processed_candidate` | Accepted processing and encoded QC; listening remains unevaluated |
| `kept_original` | Byte-for-byte copy; original defects or headroom may remain |
| `qc_fallback_original` | Processing rejected; source copied with reasons recorded |
| `error` | No accepted deliverable; CLI exits nonzero |

Auto checks hard clipping before dynamics classification. `--mode declip`
requests repair only; `--mode dynamics` selects the dynamics branch. Quiet/sparse
and high-DR material normally stays unchanged in auto. See [release-restore](skills/release-restore/SKILL.md)
for threshold overrides and limitations.

After checking statuses, finish tags, covers, lyrics and collection delivery:

```bash
python3 scripts/finish_release.py --restored "out/album-candidate" \
  --source "album/" --dest "collection/album-candidate"
```

Then evaluate the result against its source:

```bash
python3 scripts/evaluate_album.py --src "album/" --restored "out/album-candidate" \
  --out "eval/album-candidate"
```

One command measures both sides with the same instrument, applies a verdict
ladder declared before the data (true-peak ceiling on our output first, then a
DR gap, then click-like jumps; loudness never votes), lifts `report.json`
statuses and renders `REPORT.md` with the systematic shifts and the limits of
the metrics. Which command answers which question:
[docs/evaluation.md](docs/evaluation.md).

Phone delivery is a separate requested stage; verify device-side hashes.
Preserve the original source, provenance and processing report.

## Skills

| Skill | Purpose |
|---|---|
| `music-care` | Routes music requests |
| [`add-album`](skills/add-album/SKILL.md) | Adds and resumes a full release using SQLite checkpoints |
| `release-restore` | Sources, diagnoses, processes or retains, verifies and dresses a release |
| `audio-measure` | DR, LUFS, true peak, clipping and authenticity clues |
| `tracker` | Searches, compares and downloads releases |
| `add-lyrics` | Embeds lyrics into tags |
| `phone-music` | Audits and maintains a phone library |
| `split-flac-album` | Splits image+cue into tagged tracks |

Lossless routes include local downloads/rips, trackers, artist/label stores,
Bandcamp, Qobuz, Presto and CDs. Recording identity, edition and the acquired
file matter more than container labels. Catalog discovery and purchases are
distinct states. See [source selection](skills/release-restore/references/sources.md).

## Limitations and research

Repair targets supported repeated hard-clipping plateaus. Soft limiting,
arbitrary saturation, codec loss and artistic intent remain different problems.
Sparse repair can be slow; whole-track PCM memory grows with duration. Stereo
and album-level perceptual evaluation remain open. Keep originals and failures
visible in batch reports.

`research/` contains reproducible experiments; product `Preserve` modules do not
import `research/`, `lab/`, `rnext.ml`, `joblib`, `scikit-learn`, or `torch`.
Legacy runners (`restore_one.py`, `restore_per_track.py`, `release_batch.py`)
remain preserved for historical reproduction; see the
[E9 legacy & ML isolation report](docs/validation/e9-legacy-isolation-report.md)
for the `legacy → Preserve` and `research → Preserve` migration routes.
Historical spectrograms and DR reports are descriptive examples, not proof that
missing frequency content was recovered or a human restorer was surpassed.

```bash
python3 -m pytest tests/ -q
```

Code and skills: MIT, see [LICENSE](LICENSE). Referenced research code and audio
retain their own licenses; no external corpus audio or GPL implementation is
redistributed here.
