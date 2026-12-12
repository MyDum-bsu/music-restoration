# Repository hygiene audit

Reviewed on 2026-12-12 against local `master` at `1c01774bd20f10eb81edd9310915d9cfd80dcecb`. The showcase branch started at that commit. This inventory uses local refs only. No branches, worktrees or scripts were removed.

## Candidates for archival

These inactive v3 milestones are ancestors of `feat/mr-v3-fleet`. For each branch, `git cherry master BRANCH` showed zero unmatched patches. None contained merge commits outside master or had a checked-out worktree at review time. Git still lists them as unmerged because their commit IDs differ.

| Branch | Tip | Equivalent patches outside master’s ancestry |
|---|---|---:|
| `feat/mr-release-target-guard` | `db20e1a` | 2 |
| `feat/mr-v3` | `ce397d3` | 3 |
| `feat/mr-v3-2` | `42224ec` | 4 |
| `feat/mr-v3-3` | `380fa45` | 7 |
| `feat/mr-v3-4` | `8ffb04d` | 11 |
| `feat/mr-v3-5` | `b398964` | 15 |
| `feat/mr-v3-6` | `a7c3255` | 16 |

Counts overlap along the same history. The fleet tip `6100f40` and cached `origin/master` at `cd2233b` also have identical Git trees. Local master is 50 commits ahead of that remote-tracking ref.

Before archiving, recheck the tip, patch equivalence, merge commits, worktree use and any automation or open review tied to the branch name. Preserve the original tip under an archive ref to retain exact history. Patch equivalence alone does not preserve commit metadata.

```bash
branch=feat/mr-v3-6
git rev-parse "$branch"
git cherry master "$branch"
git log --oneline --merges "master..$branch"
git worktree list
```

## Keep in place

- `fix/v3-overexpansion-guard` at `fe17a47` has one unmatched patch. Review its stereo drift and full-track QC changes before considering archival.
- `feat/mr-v3-fleet` and `darkfactory/integration` share `6100f40`. The fleet branch has a worktree and the integration name may still serve automation.
- `feat/mr-v4-world-class-mastering` matches the reviewed master tip and has a worktree. Keep it while the cutover reference is in use.
- `restore_one.py`, `restore_per_track.py` and `release_batch.py` support historical reproduction. The [E9 isolation report](validation/e9-legacy-isolation-report.md) documents their role. No script removal is recommended.
