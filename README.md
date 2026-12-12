# Music Restoration v4

Restore clipped peaks in lossless albums, preserve clean tracks and verify the audio that listeners actually receive. One command ranks editions, repairs diagnosed defects, checks the decoded FLACs and publishes a tagged release with a listening report.

```bash
mr add-album "Artist - Album"
```

This command uses configured intake and can send audio excerpts for paid review and publish to private Drive. [Start offline](#start-offline) to keep everything local.

![Source selection, DSP repair, local checks and native Audio-QA, a resumable veto gate, blind ABX report and verified release](docs/assets/restoration-v4-pipeline.svg)

## What v4 changed

**+9.7 dB over the previous baseline** on seven clipped recordings at 15 dB input SDR. **10/10 clean controls** kept every decoded sample, with zero repairs and zero album gain. Tags and container bytes can change.

The table shows median improvement in waveform signal-to-distortion ratio (SDR) over the clipped input, in dB. Higher values mean closer agreement with the clean reference after level alignment. The headline is the difference between two medians, 22.479 − 12.752 = 9.727 dB.

| Offline reconstruction | Cases | Baseline `cd2233b` | A-SPADE | SS-PEW | v4 decoded FLAC |
|---|---:|---:|---:|---:|---:|
| Historical holdout at 15 dB | 7 | 12.752 | 21.367 | 21.318 | **22.479** |
| Holdout at 7, 15 and 20 dB | 21 | 11.208 | 15.744 | 17.056 | **17.287** |
| Full corpus at all three levels | 30 | 11.980 | 17.977 | 19.169 | **19.364** |

These overlapping groups come from ten public 44.1 kHz mono recordings with artificial hard clipping. Seven have been used repeatedly as a holdout. The default CPU pipeline beat the baseline and A-SPADE on 30/30 damaged cases and SS-PEW on 25/30. Delivery used **mock listening**. These tests measure reconstruction accuracy. They cannot establish listener preference or predict results on soft limiting or codec damage.

[Benchmark protocol and comparisons](docs/MR_V4_CUTOVER.md#reconstruction) · [Per-track results](docs/validation/v4-album-cases.csv) · [Clean controls and delivery checks](docs/validation/v4-albums.json)

## Start offline

From the checkout on a POSIX system with Python 3.10+, FFmpeg and ffprobe, install the CLI and check dependencies. See [setup](docs/setup.md) for system packages and optional skills.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
mr doctor --offline
```

Put an authorized lossless edition in `input` and choose a fresh output directory outside the source. Repeat `--source` to compare editions.

```bash
mr add-album "Artist - Album" --source ./input --offline --out ./release
```

Offline mode uses local processing and a mock critic. It skips network and device access. To try the report without supplying music, generate a stereo demo instead.

```bash
python -m research.v4_listening_demo --out out/stereo-studies
```

## How an album moves through v4

1. **Select a source.** The [album controller](rnext/album/pipeline.py) weighs provenance, clipping and usable dynamic range. It accepts mono or stereo integer lossless audio up to 24 bits at a common sample rate. Spectral screening can misclassify band-limited music.
2. **Repair only diagnosed defects.** Clipping plateaus or persistent DC bias can trigger an edit. Low dynamic range alone cannot. The [CPU declipper](rnext/dsp/mastering.py) estimates damaged peaks at three time-frequency resolutions while holding reliable samples fixed during reconstruction.
3. **Check the candidate.** [Local checks](rnext/album/quality.py) test level, spikes and stereo correlation. The [native Audio-QA critic](rnext/album/critic.py) compares level-matched source and candidate excerpts where the change is strongest. A `flag` or `unsure` vetoes the edit and retains the source.
4. **Verify delivery.** After vetoes, v4 recalculates shared headroom, checks track joins and decodes the tagged FLACs. If preserving protected samples conflicts with the −1 dBTP ceiling, delivery stops. Only `--allow-clean-trim` authorizes shared attenuation of protected tracks.
5. **Publish and listen.** The release includes `report.json` with per-track decisions and `report.html` with spectra and listening comparisons. Each destination is verified separately. Blind scoring is optional.

## Live Audio-QA and recovery

For a configured inbox or private Drive intake, run `mr doctor` before the first live job. Preflight checks access without spending and cannot confirm available credit.

```bash
mr doctor
mr add-album "Artist - Album"
mr status
mr resume JOB
```

By default, restoration runs on CPU. Live jobs can query metadata services, upload matched audio pairs for review and publish locally and to private Drive. `--no-drive` skips Drive only. `--qa-budget-usd USD` lowers the **$2 per-job maximum**. A zero cap blocks required listening. Use `--offline` for a mock run.

**Live QA fails closed.** A provider error, invalid response or insufficient budget stops publication before tagging. Keep the sources and private [checkpoint state](rnext/album/store.py). Replace `JOB` with the ID from `mr status`, or omit it to resume the latest job. Reuse the same `--work-dir` if specified.

Resume verifies completed work and reuses verdicts, including vetoes. Only explicit resume retries a failed request against the original cap. Repeating `add-album` reuses the failure. Resume cannot replenish an exhausted budget or resend a request whose outcome is unknown after a crash.

**Live evidence, 2026-12-12.** In [three recorded comparisons](docs/validation/v4-live.json), `gpt-6.3-astra` passed the unchanged and reconstructed pairs and flagged the injected metallic tone as `metallic_sheen`. Each pair used 15-second stereo excerpts from generated controls. The public corpus benchmark ran separately. Live Drive writes and physical phone delivery were outside this validation.

## Score a blind comparison

Open the receipt’s `blind_report` link for a repaired release. Compare A and B, identify which matches X, then record preference separately. Choose **Save answers** and score the downloaded JSON with the original private job state.

```bash
mr score-abx FILE
# For the generated demo
mr score-abx FILE --work-dir out/stereo-studies/state
```

Replace `FILE` with the ballot filename. The scorer checks the private key and X checksums, then reports identification accuracy and preference counts separately. Keep the state directory private. Validation used scripted answers. No human listening study is claimed.

[Preview the blind ballot](docs/validation/v4-blind.png) · [Preview the mastering report](docs/validation/v4-report.png)

## Reproduce and explore

Run `python -m pytest -q` for the offline suite. The [reproduction guide](docs/MR_V4_CUTOVER.md#reproduce-offline) covers downloading the public corpus once, rendering comparisons and testing recovery.

- [Album skill](skills/add-album/SKILL.md) and [skill directory](skills/) for intake, metadata and delivery options
- [Manual tuning and multi-master comparisons](skills/release-restore/references/tuning-playbook.md) for the v3 workflow
- [Evaluation guide](docs/evaluation.md) and [legacy runner isolation](docs/validation/e9-legacy-isolation-report.md) for earlier experiments

Code and skills are [MIT licensed](LICENSE). Referenced research code and audio retain their own licenses.
