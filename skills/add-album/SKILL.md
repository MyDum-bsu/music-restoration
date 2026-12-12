---
name: add-album
description: "Add an album through the full music-restoration pipeline, or resume an interrupted addition. Use for requests like ‘add Artist - Album’, ‘master and deliver this release’, or ‘continue the album job’."
---

# Add an album

Use `./mr` at the repository root or `mr` from the installed environment.
Resolve a linked skill to `skills/add-album/` and go up two directories.
On an unconfigured checkout, run `./install.sh --venv add-album music-care`
once. Run `./mr doctor` on a new worker. It checks the local tools, key file and
30 TB Drive without a paid request. Colab and ADB are optional. A readable
key alone cannot establish available credit.

For a full authorized addition, substitute the requested artist and album.

```sh
mr add-album "Artist - Album"
```

The command searches the configured inbox, then private Drive intake. Pass a
known directory with `--source DIR`, repeating it for competing editions.
For a title alone, use the matching inbox release. Disambiguate multiple
artists with the existing request context. On Drive use `intake/Artist - Album/orig/`.
Use `--tracker` for authorized tracker acquisition. Keep destinations outside
the input. The default publishes locally and to private Drive. Add `--phone`
only for requested ADB delivery. Use `--no-drive` for local publication.
Use `--require-metadata` to hold publication when a verified cover of at least
1000 × 1000 or synced lyrics for any non-instrumental track are missing.

The default runs CPU restoration and sends only changed candidates and their
original excerpts (up to 15 seconds each) to the native critic, capped at $2 per job.
Honor lower caps with `--qa-budget-usd`. For a requested longer CPU solve,
`--extended-declip` raises the budget from 400 to 640 iterations per damaged
block. Use `--colab-cu N` only for a budgeted GPU run (one T4, 4–10 CU).
For a disconnected local job use
`--offline` and `mr doctor --offline`. Its mock provides no listening evidence.

- After interruption run `mr status`, then `mr resume JOB` with the same
  `--work-dir` if supplied. Reuse the saved job and its ledger.
- A provider error stops QA before publication. After resolving a credit or
  rate limit, check remaining budget with `mr status` and use `mr resume JOB`.
  Each retry consumes a fresh reservation under the same cap. Never delete
  the ledger. An unsettled request cannot be replayed.
- A native `flag` or `unsure` verdict retains the original. If bit-exact
  retention conflicts with −1 dBTP, keep the source. Use `--allow-clean-trim`
  only with authorization for uniform album attenuation.
- Report the selected edition, processed and vetoed tracks, peak, arc drift,
  artwork, synced lyric coverage and verified destinations from the result
  and `report.json`. Open `report.html` for spectra. For an optional listener test,
  use `blind_report` and score the saved answers locally with
  `mr score-abx FILE` in the same work directory. Keep `abx-key.json` private.
  Distinguish technical checks, identification and preference.
