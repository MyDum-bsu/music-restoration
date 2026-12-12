# Evaluating a restoration: which command answers which question

For `mr add-album`, check each track's `accepted`, `critic.status` and `qc`
in `report.json`. Inspect album gain, arc drift, boundaries and the published
checksums. An `offline_mock` is a scripted response. Open `blind_report` from
the receipt to listen without seeing the measurements. Use `mr score-abx FILE`
to score a completed ballot against private state. Identification and preference
are scored separately. See the [v4 cutover results](MR_V4_CUTOVER.md) for
calibration data and limitations.

The table below also covers the standalone Preserve runner and research tools.

| Level | Question | Tool | What it can prove |
|---|---|---|---|
| 0 | Is the environment sound? | `python3 scripts/doctor.py` | Dependencies, workspace, free disk |
| 1 | Did every track get an explicit outcome? | `report.json` next to the restored album | `processed_candidate` / `kept_original` / `qc_fallback_original` / `error`, `needs_review` |
| 2 | Is the restored album better than its own source? | `python3 scripts/evaluate_album.py --src SRC --restored OUT --out EVAL` | Per-track and album verdict by a ladder declared before the data; systematic shifts; runner statuses |
| 3 | Independent delivery audit | `python3 scripts/qc_gates.py --orig SRC OUT/*.flac` | Peak / clipping / sample-jump gates against the source take |
| 4 | How close are we to master restorations? | `python3 scripts/eval_vs_masters.py --manifest M.json --out-dir OUT` | Seeded, reproducible distance-to-master tables (`better/worse/comparable`) |
| 5 | Can a listener distinguish the samples? Which do they prefer? | v4 blind report and `mr score-abx FILE`, or `scripts/listen_pack.py` for research | Identification and preference responses |

## Reading the evaluate_album report

`evaluate_album` measures the source and the restored album with the same
instrument (`audio_measure.py` plus the shared spike/band kernel in
`eval_vs_masters.measure_file`), matches tracks by the leading digits of the
stem and then by normalized name (parenthesized segments and the leading
number stripped), and lifts `restore_safe`'s `report.json` statuses into the
verdicts when the file is present.

The evaluator applies three rules in order.

1. A candidate exceeding its effective true-peak ceiling plus tolerance loses
   immediately (`orig_better/ceiling`). The fallback is −1.0 dB with 0.05 dB
   tolerance. The separate v4 publication check requires at most −1.0 dBTP.
2. Otherwise, fewer click-like sample jumps win (`spikes`).
3. Equal counts give `comparable/tie`.

DR and LUFS never decide the outcome. A gap beyond 2 LU marks
`loudness_mismatch`. `summary.json` keeps the medians (loudness
gap, DR/crest change, band shift), the gate counters (tracks at the ceiling,
DR regressions, added clipping or jumps) and the `needs_review` count. A track
flagged `needs_review` by the runner is unresolved work, not a success.

`REPORT.md` renders the same numbers plus its own limitations. Nothing in it
is typed by hand.

## Corpus-level comparison with masters

`eval_vs_masters.py` takes a manifest of `orig`/`ours`/`master` directory
triples and produces `tracks.csv`, `deltas.csv`, `albums.csv`,
`summary.json` and an optional markdown report. Selection of releases from a
rutracker-corpus jsonl is seeded and reproducible:

```bash
python3 scripts/eval_vs_masters.py --select --corpus catalog.jsonl \
        --seed 20261104 --per-master 5 --out picks.json
python3 scripts/eval_vs_masters.py --manifest manifest.json --out-dir eval-out \
        --report eval-out/EVAL_REPORT.md
```

`better` means our distance to the master is smaller than the original's
beyond a 5% tolerance — closeness to a chosen reference, not superiority over
the restorer. The first documented run of this procedure lives in
[eval-vs-masters-run.md](eval-vs-masters-run.md); its systematic findings
(quieter output, pinned true peak, darker spectrum) are the backlog for the
DSP improvements.

## Known limitations

- The evaluator measures DR, crest, clipping, spikes, LUFS and true peak
  on the full decode. The edition ranker uses excerpts.
- Metrics are engineering proxies: they prove output constraints and
  dynamics/spectrum shifts, never listening preference. ABX proves
  distinguishability, not preference; both are separate loops.
- Band shift mixes level change with tonal change; read it as an indicator.
- The verdict compares against the source take, not against the original
  studio intent or a named restorer's output (use level 4 for that).
- Handpicked regression albums establish specific fixes, not broad
  superiority; frozen holdout selection by artist/album is future work.

## Reproducing any number

- One cell of `tracks.csv`: `python3 scripts/audio_measure.py --json /tmp/x.json "<file>"`.
- A whole album evaluation: re-run the same `evaluate_album` command — the
  measurement and the ladder are deterministic.
- A corpus run: the seed is recorded in `summary.json`; rebuild the manifest
  and re-run. Unmatched tracks are reported, never filled.
