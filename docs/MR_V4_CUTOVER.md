# Music Restoration v4 cutover

**The offline gates passed and all three live comparisons returned native verdicts.**
On 2026-12-12 the critic passed the unchanged and reconstructed pairs and
flagged the added metallic tone. A provider failure now stops publication at QA.

On seven repeatedly evaluated public holdout recordings at 15 dB input SDR,
median reconstruction gain went from 12.752 to 22.479 dB after offline delivery
with mock acceptance. The default beat both the baseline and A-SPADE
on all 30 damaged cases. It beat SS-PEW in 25 cases, rising to 27 with the
longer run. Both preserved all ten clean controls sample for sample.

The local range is `cd2233b..feat/mr-v4-world-class-mastering`. The tested
implementation spans `cd2233b..2303e92`. The initial `origin/master` was
`cd2233b563a7bbdd6f75231b043dacff78043fd1`. The cutover report follows
the implementation in a separate documentation commit.

## One command per album

From this checkout on a POSIX worker, install once and run the read-only preflight.
The repository's `.agents/skills/add-album` link exposes the same instructions
to [Codex sessions inside the checkout](https://learn.chatgpt.com/docs/build-skills).

```bash
./install.sh --venv add-album music-care
source .venv/bin/activate
mr doctor
```

Put the authorized release under the configured `inbox/Artist - Album/` or the
private Drive base at `intake/Artist - Album/orig/`. The default base is
`gdrive:darkfactory-storage/music-restoration`. Use the [add-album skill](../skills/add-album/SKILL.md)
and run the following command.

```bash
mr add-album "Artist - Album"
```

The checkout also has an executable `./mr`. Local albums go under `restored/` in
the configured data root. Drive publication goes under `Albums/`. A new job can
send matched audio excerpts to the critic, query metadata services and publish to
private Drive. The default uses CPU and allows up to $2 for listening per job.

| Need | Option or action |
|---|---|
| Local test with no network, phone, GPU or charges | `./mr add-album "Artist - Album" --source ./input --offline --out ./release` |
| Compare available editions | Repeat `--source DIR`, or put edition directories under the inbox release. Keep output and scratch outside the source. |
| Use a separate library or output | `--library DIR` searches a specific inbox. `--out DIR` selects the final directory. Existing different releases are never replaced. |
| Use an authorized tracker | `--tracker` enables acquisition if local and Drive intake miss. It needs existing tracker authentication and a supported torrent client. |
| Omit Drive or include a handset | `--no-drive` skips Drive only. `--phone [SERIAL]` adds an authorized ADB device. |
| Require complete metadata | `--require-metadata` holds delivery for missing artwork or missing timed lyrics on non-instrumentals. |
| Limit new listening requests | `--qa-budget-usd N` lowers the cap. A zero cap stops live QA if a proposal needs listening. `--offline` explicitly uses a mock. |
| Spend more CPU time on clipped peaks | `--extended-declip` uses 640 iterations per damaged block. The default is 400. Both use the same safety limits. |
| Request an optional GPU candidate | `--colab-cu N` permits one T4 allocation with 4–10 CU reserved. It sends the affected tracks to Colab. |
| Resume | Run `mr status` to see the pending stage, unit and attempt counts, then `mr resume JOB`. Use the same `--work-dir` or `MR_STATE_DIR`. The default state lives under the local XDG state directory. |

**When preserving samples conflicts with −1 dBTP, publication stops.** The source
is left intact. Only explicit `--allow-clean-trim` permits one shared attenuation
of protected tracks. This changes PCM. Changing options creates a separate job
and budget. Keep the original job directory, ledger and sources for recovery.

**If live QA stops**, the command exits nonzero before tagging or publication.
Check `mr status` for the job ID and USD exposure. After restoring credit or
resolving a rate limit, run `mr resume JOB` with the same state directory.
Only resume authorizes a fresh attempt for a previously failed HTTP request
or request/response error. Repeating `add-album` reuses the failure.
Resume reuses completed verdicts, including flags, and reserves another
$0.073728 for each retry against the original job cap. It cannot recover an
exhausted job budget or replay an unsettled request after a crash. Previously
published releases remain protected from replacement.

Check the command's JSON receipt for processed tracks, vetoes, coverage and
verified destinations. Inspect `report.json` for per-track evidence and
`report.html` for the spectrograms and randomized A/B/X audio from decoded
delivery. The answer key stays in private state.

For a human test, open the receipt's `blind_report` link on a release with
repairs. This hides the measurements and spectra. Switch between A, B and X,
choose which sample matches X and record preference separately. Use **Save
answers**, then run `mr score-abx FILE` on the worker with the job's original
work directory. It checks the private key and the randomized X checksums and
reports correct identifications and preference counts. Scoring is optional
and has no effect on the job or its budget. The browser test used scripted
answers. No human listening result is claimed.

### Try the listening report without an album

Run the [offline demo](../research/v4_listening_demo.py) from the repository
root. It generates its own audio, artwork and timed annotations, runs the
actual CLI and checks the decoded result and an identical resume. It needs
no credentials, remote storage or downloaded music.

```bash
python -m research.v4_listening_demo --out out/stereo-studies
```

Open the printed `blind_report` link. After saving the ballot, use
`./mr score-abx FILE --work-dir out/stereo-studies/state`. The public
folder is `out/stereo-studies/release/`. Keep the sibling state directory
private. Preview the [mastering report](validation/v4-report.png) and
[blind ballot](validation/v4-blind.png).

## What changed

At `cd2233b` the benchmark's automatic path used `select_restoration` with
A-SPADE v2 and a dynamics fallback. The CPU cascade, shared headroom,
`agent_tune.py`, multi-master comparison and cloud worker were separate
entry points. The [v4 controller](../rnext/album/pipeline.py) owns six stages.

1. **Discover and rank editions.** Verify codec and precision, parse EAC logs,
   CUEs and tracker evidence, measure a spectral shoulder, cutoff and resampling images,
   and prefer usable dynamic range over heavily clipped remasters. A suspected
   lossy source is quarantined. A cutoff is a heuristic and can misclassify
   band-limited music. Multi-track CUE images retain pregap samples. Delivery
   supports common-rate mono or stereo integer lossless input up to 24 bits.
2. **Diagnose each track.** Store the blind clipping mask and forensic measurements.
   Require plateau evidence or persistent DC bias to initiate an edit. Exclude
   periodic sinusoidal crests and plateaus lacking reliable amplitude information.
   Low DR, narrow bandwidth and negative correlation alone never trigger an edit.
3. **Tune and restore.** The [CPU solver](../rnext/dsp/mastering.py) alternates
   three STFT resolutions over overlapping blocks, reduces a Wiener noise floor
   and projects sign and peak constraints while fixing reliable samples.
   Subsequent level matching, wet mix and album gain are separate operations.
   The optional CNN trains on further clipping of reliable samples of the same track.
   A busy lease, missing credentials, low CU or failed validation selects CPU.
   The legacy Demucs and BS-Roformer paths, spectral declipper and AudioSR remain
   available for explicit experiments. Separation and generated bandwidth are
   excluded from automatic mastering because they can add material.
4. **Gate audio.** Test candidate level, spikes and phase, then apply the native
   veto. A `flag` or `unsure` verdict retains the original. A bad response
   or absent credit interrupts the job. Recompute shared headroom after vetoes. Preserve 16 samples on each
   side of a join and taper the correction over up to 5 ms. Verify decoded
   crossing, slope and curvature errors, continuous true peak, correlation
   change of at least −0.02 and inter-track loudness drift of at most 0.5 LU.
5. **Tag and verify.** Match local information, MusicBrainz and Discogs by release
   identity and track count. Verify decoded artwork of at least 1000 × 1000
   from local files, the [Cover Art Archive](https://musicbrainz.org/doc/Cover_Art_Archive/API)
   or Discogs. For a split image, place per-disc files such as `01 - North.lrc`
   beside the CUE with matching track number and title. Prefer valid sidecar
   or embedded LRC, then LRCLIB. Genius supplies
   plain text only. Missing coverage is reported. Optional `DISCOGS_TOKEN` and
   `GENIUS_ACCESS_TOKEN` enable those providers. Reopen the tagged FLAC and
   check the actual samples. Sibling `masters/<alias>/` editions beside `orig/`
   can be aligned and compared after selection without affecting reconstruction.
6. **Publish.** Stage and verify each destination separately. Use local SHA-256,
   remote MD5 plus size and complete inventories on Drive, and device SHA-256
   with MediaStore scan acknowledgements for phone media. A fresh job checks
   for an occupied destination before acquisition or spend. Publication rechecks
   files even after a successful preflight. A previously verified destination remains valid.

The [state store](../rnext/album/store.py) uses SQLite WAL, synchronous commits,
kernel locks and fsynced artifact manifests. It reconciles both sides of a rename,
pins the input audio, track order and destinations, and rechecks committed files.
An interrupted calculation can restart. Verified work is reused, including
completed transfers. An unsettled reservation survives a crash and prevents
resubmission of that request. Each destination commits independently. An interrupted
external acknowledgement can require rechecking or repeating an idempotent scan.

## [OFFLINE BENCHMARK]

### Edition screening

The [transcode benchmark](validation/v4-transcodes.csv) used ten original
44.1 kHz recordings and 30 derived files, plus synthetic controls. The
public recordings were encoded with FFmpeg 6.1.1 and libmp3lame at three
bitrates, then decoded into 96 kHz FLAC. The file hashes matched across
screens. The combined screen adds a test for
faint mirrored energy that follows an earlier sample clock. In 80 ms windows
it requires at least 400 Hz of aggregate support, four effective observations
and low coherence on both offset controls. It checks 44.1 and 48 kHz clocks
only on high-rate input.

| Input | Cases | Flagged by cutoff alone | Flagged by combined screen |
|---|---:|---:|---:|
| Public originals | 10 | 0 | 0 |
| 128 kbps → 96 kHz FLAC | 10 | 6 | 10 |
| 192 kbps → 96 kHz FLAC | 10 | 5 | 10 |
| 320 kbps → 96 kHz FLAC | 10 | 6 | 10 |
| Synthetic native-rate controls at 88.2–192 kHz | 112 | 0 | 0 |
| Synthetic MP3 → 96 kHz FLAC | 20 | 10 | 20 |
| Additional low-band MP3 → 96 kHz FLAC | 24 | 4 | 24 |

In total the combined screen flagged 74/74 MP3 transcodes and 0/122
native controls. On the historical holdout, the cutoff alone detected
12/21 transcodes and the combined screen detected 21/21.
The screen was developed using calibration and synthetic
signals. The first version excluded 1 kHz at each end of the spectrum and
missed three quiet 48 kHz synthetic transcodes. A 200 Hz exclusion allows
both 100 Hz offsets and the window's main lobe while retaining low notes.
This caught 24/24 additional quiet cases, up from 4/24, and recovered the
three earlier misses. The last two development sets are separate from the
public recordings. Results depend on encoder, resampler and content. The
extra check can also catch an upsampled lossless source. A flag identifies
a suspect edition for review and cannot establish MP3 ancestry.

### Reconstruction

Ten SHA-256-pinned mono recordings from the [public declipping benchmark](https://rajmic.github.io/declipping2020/)
were evaluated at 44.1 kHz. Each appears clean and at three clipping severities.
Three recordings form the calibration set. The remaining seven are the repository's
historical holdout. These are public, repeatedly evaluated recordings. There was
no new sealed evaluation or human remaster listening study.

Each entry is median gain in dB over degraded input. Waveform SDR uses one
least-squares scalar and no time shift. The baseline was rendered from the
original checkout. The supplied A-SPADE and SS-PEW waveforms are independent
reference arms. Solver WAVs include standalone headroom. The last column uses
decoded tagged FLAC after all six stages with `offline_mock`. No clean reference
goes into the album processor.

| Subset | Cases | `cd2233b` | A-SPADE | SS-PEW | v4 WAV | v4 FLAC |
|---|---:|---:|---:|---:|---:|---:|
| Historical holdout at 15 dB | 7 | 12.752 | 21.367 | 21.318 | 22.480 | 22.479 |
| Holdout at all levels | 21 | 11.208 | 15.744 | 17.056 | 17.287 | 17.287 |
| All at 7 dB | 10 | 7.272 | 13.701 | 14.157 | 14.814 | 14.813 |
| All at 15 dB | 10 | 13.749 | 21.384 | 21.496 | 22.759 | 22.758 |
| All at 20 dB | 10 | 18.011 | 21.621 | 21.730 | 23.569 | 23.569 |
| All damaged | 30 | 11.980 | 17.977 | 19.169 | 19.365 | 19.364 |

The [older known-mask prototype](validation/clipping-holdout.csv) had a
17.356 dB median on the original seven. Its protocol differs from the automatic
baseline. The minimum delivered gain across the 30 was 7.254 dB. Median
**paired** advantages were 5.272 dB over the baseline, 1.814 dB over A-SPADE
and 0.490 dB over SS-PEW. The corresponding win counts were 30, 30 and 25.
On the seven, the win counts were 7, 7 and 6. Across all 21 holdout cases
they were 21, 21 and 17.

SS-PEW won on violin at 15 dB by 0.558 dB, bassoon at 7 and 15 dB by
1.327 and 1.346 dB, Sarasate guitar at 7 dB by 0.112 dB and Schubert piano
at 20 dB by 0.053 dB. See [solver cases](validation/v4-cases.csv),
[solver summary and implementation hashes](validation/v4-summary.json),
[delivery cases](validation/v4-album-cases.csv) and [album results](validation/v4-albums.json).

### Multi-master Arena

`scripts/eval_vs_masters.py` evaluated three ten-track releases, each with
the clean reference, clipped input and four rendered arms. These are mean
absolute gaps to clean for the WAV comparison. Smaller gaps indicate closer
summary measurements. DR and crest alone cannot establish fidelity.

| Arm | DR14 | Crest dB | True peak dB | Loudness LU | Band RMS dB |
|---|---:|---:|---:|---:|---:|
| Clipped input | 6.400 | 8.356 | 9.145 | 1.556 | 3.823 |
| `cd2233b` | 0.533 | 0.464 | 0.467 | 0.106 | 0.528 |
| A-SPADE | 0.267 | 0.558 | 0.574 | 0.055 | 0.472 |
| SS-PEW | 0.333 | 0.402 | 0.408 | **0.033** | 0.630 |
| v4 | **0.233** | **0.341** | **0.364** | 0.052 | **0.302** |

All five gaps decreased against the original code. SS-PEW retained the closest
integrated loudness. A separate window experiment on the nine calibration
cases tested a Blackman window, shifted frame grids and their combination.
None cleared the preset 0.15 dB median paired improvement. The production
solver retained its Hann windows.

### Optional longer CPU run

Three further trials on the nine calibration cases tested smoothing the
gradient across frames, a steeper shrinkage curve and a longer schedule.
Their median paired SDR changes were +0.046, −2.512 and +0.163 dB. Only
the last qualified for a full comparison. Before running it I required
at least +0.10 dB median paired improvement on the 21 holdout cases to
justify a default with 60% more iterations. I also required higher mean
holdout gain, no individual regression worse than 0.5 dB, no reduction
in group medians or reference win counts and intact safety checks.

The longer schedule improved 17 of 21 holdout cases by a median **paired**
change of +0.089 dB across all 21. The mean change was +0.120 dB. It improved
23 of the 30 damaged cases and the largest loss was 0.252 dB. It missed
the default-switch criterion. Use `--extended-declip` to opt in. Here are
the [decoded results](validation/v4-extended/v4-albums.json) and
[individual cases](validation/v4-extended/v4-album-cases.csv).

| Subset | Median gain at 400 | Median gain at 640 | Wins over SS-PEW at 640 |
|---|---:|---:|---:|
| Original seven | 22.479 dB | 22.638 dB | 6/7 |
| All holdout levels | 17.287 dB | 17.621 dB | 19/21 |
| All damaged | 19.364 dB | 19.714 dB | 27/30 |

The 640-iteration delivery beat the baseline and A-SPADE on all 30.
SS-PEW led on bassoon at 7 and 15 dB by 0.960 and 0.904 dB and on violin at
15 dB by 0.429 dB. All ten clean controls retained identical samples. All
[12 stereo cases](validation/v4-extended/v4-stereo.json) passed, with a
minimum correlation change of −0.000494 and no new clicks.

### Spectral and time-domain checks

A [separate comparison](validation/v4-fidelity.csv) reopens the final FLACs,
baseline WAVs and public files. It uses one least-squares gain per track, with
no local gain adjustment or time shift. The table shows medians over **all 30
damaged cases / 21 holdout cases**. Lower is better in every column.

| Arm | Spectral convergence % | Envelope error dB | First-difference error % |
|---|---:|---:|---:|
| Clipped input | 13.284 / 13.323 | 0.912 / 0.723 | 32.021 / 31.890 |
| `cd2233b` | 2.730 / 2.809 | 0.118 / 0.111 | 8.926 / 10.730 |
| A-SPADE | 2.162 / 2.611 | 0.067 / 0.065 | 5.635 / 7.016 |
| SS-PEW | 1.637 / 1.653 | 0.052 / 0.060 | 4.803 / 5.174 |
| v4 FLAC | 1.486 / 1.655 | 0.048 / 0.040 | 4.505 / 5.312 |
| [v4 FLAC at 640](validation/v4-extended/v4-fidelity.csv) | 1.465 / 1.620 | 0.046 / 0.037 | 4.409 / 5.151 |

Spectral convergence is the relative error in STFT magnitudes, averaged over
512, 2048 and 8192 sample Hann windows with 75% overlap. Envelope error is
the 95th percentile absolute RMS level difference in 50 ms windows with 50%
overlap, excluding reference windows more than 60 dB below the loudest one.
The last column measures relative error in the sample-to-sample differences.
Both percentages use the Euclidean norm of the error divided by that of the
reference. On the holdout SS-PEW has slightly lower median spectral and
first-difference errors than default v4. Paired comparisons favored default
v4 in 17 and 20 of those 21 cases respectively. The longer schedule has
the lowest medians in all three columns. None of these measures can
establish preference.

### Decoded delivery and stress tests

All ten public clean controls had **bit-exact decoded PCM, zero false-positive
repairs and zero album gain**. Tags and container bytes can change. A second
ten-track stereo control in pytest also checks that a clean release never reaches
the critic. The 30 damaged public cases were all processed by the offline pipeline.
Across the four public albums the worst peak was −3.815 dBTP, with a separate
FFmpeg reading of −3.822 dBTP. Maximum arc drift was 0.000051 LU, measured as
the range of changes in integrated loudness after accounting for shared gain.
All 36 joins had zero crossing-step error and zero new clicks. This tests changes
introduced by the pipeline. Existing source discontinuities can remain.

Two further CLI runs used stereo 24-bit FLAC at 96 and 192 kHz. Each contained
two synthetic gapless tracks, one with inverted polarity, a 1200 × 1100 cover
and timed sidecars. Both runs kept all samples and rates, verified the embedded
cover, reported two synced tracks and returned identical receipts on resume.

The raw detector also marked 18 clean sampled sinusoids with two equal samples
at each crest, and three intentional square waves. All 21 produced changed
solver proposals in an isolated probe. A new per-channel check tests whether
the first differences obey the sinusoid recurrence within quantization and
dither error. It also abstains when no varying reliable samples remain.
Both CPU and neural entry points now preserve the 21 probes and 18 dithered
variants. All 18 genuinely clipped sine counterparts retained their masks.
The change preserved the 40 public and 12 stereo development masks. These
checks reduce the observed false positives. No blind detector can prove the
intent behind every plateau.

The [stereo development album](validation/v4-stereo.json) used 12 synthetic 48 kHz
tracks, including an inverted channel, asymmetric clipping, delay and pan,
sharp attacks, dither and a quiet tail. All eight damaged cases improved, with
median gain 9.668 dB. All four negative controls, including intentional saturation
and soft limiting, were PCM-identical. All 12 passed the decoded stereo checks.
The lowest correlation change was −0.000488. The worst peak was −2.027 dBTP,
arc drift was 0.036 LU and none of 11 joins gained a click.

The first run exposed late clipping masked by an earlier loud passage. Its
4.259 dB gain came with 1.812 dB band-shape error, over the 1.5 dB test limit.
A shorter secondary window now requires existing channel, polarity and level
evidence. It recovered 3,750 missed samples, leaving all 40 public masks
unchanged. The development case reached 12.199 dB gain and 0.346 dB
band-shape error. This test informed development.

The [peak sweep](validation/v4-peaks.json) used 64 authorized-trim simulations
with noise, sinc pulses and tones between 0.2 and 0.499 cycles per sample.
All started near −1.06 dBTP on the 4× meter. A 44.1 kHz quarter-rate sine
measured −0.915 dBTP in FFmpeg. The new guard takes the largest of 4×
polyphase, FFmpeg R128 with a rounding allowance, and 8× Kaiser interpolation.
It flagged 12 inputs. A separate 16× check found 11 violations. After applying
the planned attenuation and requantizing, **zero of 64 exceeded −1 dBTP** on
either check. The highest independent 16× reading was −1.019 dBTP. Seams also
use 16× interpolation. These are sampled estimates of the underlying peak.

### Optional neural candidate on CPU

On four-second synthetic controls, the [model comparison](validation/v4-neural.csv)
used one CPU thread and PyTorch 2.15.0+cpu. The median gain of the CNN alone
on nine damaged inputs rose from 2.866 to 3.580 dB after stabilizing initialization
and crop sampling. Eight improved. One dropped 0.141 dB. The clean control
remained identical.

The [selector replay](validation/v4-selector.csv) withheld clean targets until
after the decision. Both methods were tested by further clipping reliable peaks
in a held-out portion of the track. At `82f791d` the aggregate proxy selected one
learned result that lost 2.671 dB to CPU DSP. The revised selector requires
a majority of active validation blocks and a 5% error advantage even if any one
block is omitted. It kept CPU DSP on all nine. Mean gain rose from 6.024 to
6.321 dB, with unchanged median 6.220 dB. With `--extended-declip` the same
selector also kept CPU DSP on all nine, with 6.318 dB mean gain and a 6.217 dB
median. These are development controls.
They provide no evidence for routinely buying GPU time.

### Crash recovery and delivery

The [forced-exit sweep](validation/v4-recovery.json) killed a disposable
two-track job **37 times**. Each of 18 checkpoints was interrupted once before
and once after its journal rename. Another kill followed the public directory
rename. The six stages accounted for 4, 4, 6, 6, 12 and 5 kills in order.
There were 21 attempts for 18 checkpoints. The outer track restarted twice
while awaiting its nested block, and publication verified the existing tree
once after its rename. The block was solved once. No public rename repeated,
the source and publication hashes stayed fixed, SQLite passed its integrity
check and a final resume returned the identical receipt. A second sweep
reproduced the result. This tests process death on local POSIX storage.

During a worker migration the first four-album run committed 228 checkpoints
in 229 attempts. Only `tune_and_restore` unit `005` in the 7 dB album needed a
second attempt. A fresh run completed all 228 on the first attempt and produced
the same 40 FLAC hashes. The [block journal](../rnext/album/blocks.py) added
afterwards persists masked samples by channel and block. In a separate forced
exit after the first block, both completed blocks recorded one solve each
across recovery and two resumes. Corrupting one block caused just that block
to be solved again.

A later PTY restart interrupted report rendering on track 4 in the 20 dB
album. The journal passed SQLite integrity checks. Resume completed all 258
checkpoints in 259 attempts. Only the unfinished report retried. All 30 solver
blocks ran once. The 40 FLAC hashes and scores matched the independent run.
The stereo run completed 81 checkpoints in 81 attempts, including 14 solver
blocks. All 12 FLAC hashes matched. Both ledgers were empty.

Fresh runs at both 400 and 640 iterations each reached 258 public and 81
stereo checkpoints with one attempt per checkpoint. Each reproduced all 52
FLAC hashes and all 150 additional fidelity rows from its earlier run.
Resuming the ten jobs across both schedules left 678 checkpoint rows, 466
published file hashes and all ten receipts unchanged.

Tests also kill the process between artifact rename and SQLite commit, reject
a real MP3 transcoded to 96 kHz FLAC and exercise brickwall, gapless, DC and phase
controls. One test flags an actual declip. Another inserts a modulated 4.7 kHz
residue between seconds 17 and 19 of a DC correction. The mock verifies the
residue in the candidate WAV alone before issuing its scripted veto. Both
deliveries retained the original PCM. Missing artwork and timed lyrics can be
supplied on successive resumes without repeating listening. A real rclone
binary using an isolated local alias with simulated capacity completed one
intake copy, one publication copy and one rename. Resume repeated none.
ADB transfer, hash failure, rescan
and replacement tests used device doubles. Chromium exercised the offline
report, audio switching and mobile layout. No personal release was uploaded.

### Listening report checks

The synthetic demo split one continuous 48 kHz stereo signal into three
18-second tracks. The delivered SDR gains were +6.459 dB for the clipped
attack and +30.113 dB for the DC bias. The third track was sample-exact.
Both joins kept the original step, slope and curvature. The peak was
−4.134 dBTP. All three FLACs had the 1500 × 1500 spectral cover and timed
annotations. An independent run reproduced the input files, masters, cover,
sidecars and spectra. Each blind comparison contained 15 seconds of audio.
The randomized X matched exactly one alternative after decoding.

Chromium at 375 and 1200 pixels opened the report without external requests,
including after unpacking a copy in a different directory. Switching from A
to X continued at 4.7 seconds. Blind mode hid the measurements and refused an
incomplete ballot. Two scripted responses scored consistently with the private
key and left all 19 release files unchanged. No preference was measured.

### Late clipping on full-length tracks

A [nine-minute stress test](validation/v4-long.json) looped the same synthetic
performance with a quarter-second crossfade and split it at frames 8,640,317
and 17,279,953. Only seconds 164–176 of the middle track were clipped. A separate
exhaustive search and the streaming selector both chose frame 7,805,786
(162.621 s). The 15-second window contained 99.26% of the gain-aligned
residual energy. Both exported WAVs measured −20.005 LUFS in FFmpeg.
For each WAV, one scalar gain followed by PCM16 rounding reproduced every
sample of the selected interval.

Scale-aligned SDR went from 30.198 to 37.139 dB on the whole middle track
and from 19.514 to 26.277 dB inside the damaged passage. All 21,027 changed
channel samples fell within that passage. Both neighbors remained PCM-exact.
The release peaked at −3.522 dBTP. FFmpeg measured −3.531 dBTP across all
5,400 consecutive 100 ms blocks of the concatenated delivery. Neither join
changed. Arc drift was 0.019 LU and the lowest correlation change was
−0.000122. Resume kept the same 26 checkpoints, four solved blocks and 16 files.
The receipt includes the generation parameters and decoded audio hashes.

### Test results

On 2026-12-12 the offline suite passed **557/557** tests in 691.08 s.
The CLI regression holds publication after a simulated credit failure, then
resumes the same job and honors both `flag` and `unsure`. Ledger tests
cover a successful retry, repeated 429s, cap exhaustion and a crash during
retry. The funded control receipts also matched an offline replay of the
two control requests, including their SHA-256 hashes.

At `2303e92`, Python 3.12.3 in the checkout and Python 3.10.22 in a clean
Git archive each passed **555/555** pytest cases. The two JUnit files listed
the same test IDs, including 151 cases in the album and v4 mastering modules.
Neither run reported a skip, error or failure. The historical suite passed
**87/87** on Python 3.12.3. It launches the project tests internally, so the
555 cases from that interpreter are counted once. A prior worker disruption
caused five historical checks to hit subprocess timeouts. The complete rerun
passed with the original timeout limits.

The archive used an isolated home and the documented installer. The project
skill link resolved correctly, both entry points passed the offline doctor
and an album added with installed `mr` returned the same receipt from
`./mr resume`. The listening demo completed 28 checkpoints in 28 attempts
on both interpreters and reproduced the SDR gains to three decimal places.
A separate wheel install also passed the offline doctor.
All changed Python files passed Ruff's F checks. The retired-model scan
returned zero matches.

## [LIVE VALIDATION <= $2 / <= 10 CU]

The [sanitized live receipts](validation/v4-live.json) cover generated controls
only. No paid test is part of CI or the offline reproduction commands.

On 2026-12-12, both `--native controls` and `--native restoration` exited
successfully using the same fresh `--state-dir`. Each request sent two 15 s
stereo WAV excerpts at 44.1 kHz to `gpt-6.3-astra` on `/v1/responses`.
All three returned HTTP 200 and `status=native`.

| Comparison | Start (s) | Verdict | Defects | Input / output tokens | Estimated USD |
|---|---:|---|---|---:|---:|
| Unchanged | 0 | pass | None | 852 / 79 | $0.009976 |
| Added metallic tone | 1.940408 | flag | `metallic_sheen` | 852 / 71 | $0.009656 |
| Clipped source vs reconstruction | 1.816553 | pass | None | 852 / 75 | $0.009816 |

The critic reported ringing around 4–9 s in the damaged excerpt. The
reconstruction pass means it heard no new defects on this excerpt. It
does not establish listener preference or channel separation. The local
stereo gate runs independently. Exported levels matched within 0.000015 dB
near −20 LUFS. The two controls reserved $0.147456. Including restoration,
the ledger reserved **$0.221184** against a $0.50 cap and recorded
**$0.029448** in estimated usage from returned token counts. These figures
exclude the earlier two HTTP 429 attempts, which reserved $0.147456 in a
separate ledger and returned no usage.

The earlier Colab Pro+ run used one Tesla T4 for two four-second PCM24
controls at a reported 1.32 CU/hour. The clean control was sample-exact.
The clipped candidate failed its held-out error test and passed through
unchanged at 27.728 dB SDR. Worker time was 11.345 s. The session stopped
and no active session remained. The run reserved 10 CU and the observed
balance delta was zero. Delayed billing is possible.

The T4 ran the neural source at `39507b4`. Later learning and
selection changes have **CPU-only** validation. No second allocation was made.

The earlier 429 attempts used a 10 ms search grid. In an offline stress test
with two opposite-channel impulses exactly 15 seconds minus one sample apart,
that grid missed one impulse at all five rates. The current selector sums
entering and leaving residual power at every native sample position. It
captured both impulses at 8, 11.025, 44.1, 48 and 96 kHz, with a maximum
exported level difference below 0.00003 dB. The funded comparisons used this sample-level selector.

The [critic](../rnext/album/critic.py) reads only `OPENAI_API_KEY` from
`~/.config/darkfactory/openai-api.env`. It maximizes the energy of the
gain-aligned stereo residual over 15 seconds, bounds duration and WAV size,
rechecks matched levels within 0.1 dB and submits two native audio inputs.
See the [audio input guide](https://developers.openai.com/api/docs/guides/audio-understanding)
and [Responses request format](https://developers.openai.com/api/reference/resources/responses/methods/create).
The request allows no tools or automatic retries. New metallic sheen, swishing,
harshness, smearing, pumping, collapse, clicks or other defects veto the edit.

The ledger reserves 4,096 input tokens at $8 per million and 1,024 output
tokens at $40 per million using the [standard rate assumptions](https://developers.openai.com/api/docs/pricing).
Review rates before changing model or tier. The $2 cap permits at most 27
attempts including retries under this reservation. Usage estimates never replenish
authorization. Uncertainty consumes the reservation. Insufficient remaining
authorization stops QA before publication. The GPU uses a separate local lease,
a pre-reservation, rate and elapsed-time guards, and verified teardown.

Read-only preflight found a readable key, an authenticated idle Colab account
and `gdrive:` reporting 32,985,348,833,280 bytes total. ADB was unavailable.
Preflight cannot establish provider credit, native listening quality or handset
delivery. No live Drive write or physical phone transfer was tested.

## Reproduce offline

From the repository root, activate the environment and install the development
extra with `python -m pip install -e '.[dev]'`.
Populate the [public corpus](validation/declipping-corpus.json) once
with `python research/fetch_declipping.py --out data/declipping` if needed.
The remaining commands use cached audio and local processing. Use an empty
directory for each paired WAV render.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
./mr doctor --offline
python -m pytest -q
python -m pytest -q oracle/*/test_eval_vs_masters.py \
  oracle/*/test_evaluate_album.py oracle/*/test_material_constraints.py
# All historical checks, including another complete run of tests/
python -m pytest -q --import-mode=importlib oracle

python research/fetch_declipping.py --cached-only --out data/declipping
mkdir -p out
run=$(mktemp -d out/v4-repro.XXXXXXXX)
manifest=data/declipping/benchmark-manifest.json
python research/bench_declipping.py --manifest "$manifest" --engine baseline --out "$run/before"
python research/bench_declipping.py --manifest "$manifest" --engine v4 --out "$run/after"
python -m research.v4_benchmark --before "$run/before" --after "$run/after" --out "$run/arena"
python -m research.v4_album_benchmark --out "$run/albums"
python -m research.v4_fidelity --before "$run/before" --albums "$run/albums" --out "$run/fidelity"
python -m research.v4_stereo_benchmark --out "$run/stereo"
python -m research.v4_peak_benchmark --out "$run/peaks"
python -m research.v4_transcode_benchmark --out "$run/editions"
python -m research.v4_recovery --out "$run/recovery"

# Optional longer CPU schedule
python -m research.v4_album_benchmark --extended-declip --out "$run/albums-640"
python -m research.v4_stereo_benchmark --extended-declip --out "$run/stereo-640"
python -m research.v4_fidelity --before "$run/before" --albums "$run/albums-640" --out "$run/fidelity-640"
```

The baseline switch calls the original `select_restoration` API. All eight
source hashes in the original render's protocol matched `cd2233b`, and all
eleven in the v4 protocol matched the tested implementation. The paired
checker verifies the input and reference pins, reads the actual WAV files
and runs the Arena. The album checker verifies the published checksums and
cross-checks decoded files using a separate FFmpeg EBU R128 invocation.
For the optional neural controls with local PyTorch installed, run
`python -m research.v4_neural_benchmark --compare-solver` and repeat with
`--extended-declip`. PyTorch is optional for CPU album processing.

### Audit scope

The full historical oracle directory uses repeated test filenames, so the
command above selects importlib mode. An isolated archive of `cd2233b` gave
62 passes and 25 failures. The [dated review](code-review-2026-11-02.md)
records the twelve project checks. The old fixed-depth root lookup pointed
outside the checkout after the oracle moved. It now finds the nearest project.
Tracker source labels and their unchanged scores live together in the planner.
The lyrics and phone instructions reference the installed helpers.

Three stale evaluator tests encountered during the audit assumed a
DR vote retired at `c8f2959` or an obsolete staging helper. The focused
oracle tests now check the existing spike and ceiling rules, independence
from DR and preservation of the staged file on failure. Evaluator thresholds
were unchanged. The v4 delivery ceiling is checked directly.

The base lacked a historical E4 manifest still expected by the E6–E9
provenance checks. The [isolated archive](../research/frozen/e4/README.md)
restores its 18 original pins and checks the four diverged production files
separately. E8 development evidence was regenerated. This restores the
historical audit only. No sealed audio was opened or new sealed qualification
claimed.
