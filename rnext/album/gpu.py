"""One optional, time-bounded T4 session per album. No model or VM retries."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

from rnext.album.store import BudgetExceeded, LeaseBusy, State, canonical, exclusive, fingerprint, sync_dir
from rnext.cloud import colab_runner as colab
from rnext.cloud.metrics import sha256_file

MAX_CU_MICRO = 10_000_000
REQUEST = "one-t4-neural-album"


class TeardownError(RuntimeError):
    """Do not declare CPU recovery complete when a VM may still be running."""


def _usage(text):
    match = re.search(r"Usage rate:\s*([0-9]+(?:[.][0-9]+)?)/hr", text)
    count = re.search(r"Active assignments:\s*([0-9]+)\b", text)
    if not match or not count:
        raise colab.ColabError("unrecognized CU monitor output")
    return float(match.group(1)), int(count.group(1))


class _BoundedRunner:
    """Apply one wall deadline to provisioning, transfer, inference and downloads."""
    def __init__(self, pending, cap, runner):
        self.pending = pending
        self.cap = cap / 1e6
        self.runner = runner
        self.deadline = None
        self.rate = None
        self.attempted = False
        self.stopped = False
        self.history = []

    def __call__(self, cmd, **kwargs):
        # The existing album runner generates a private --config before --auth.
        verb = cmd[5] if "--config" in cmd[:2] else cmd[3]
        self.history.append(verb)
        if verb == "new":
            if self.attempted or cmd[-2:] != ["--gpu", "T4"]:
                raise colab.ColabError("only one T4 allocation is permitted")
            self.attempted = True
            record = dict(session=cmd[7], config=cmd[2], auth=cmd[4])
            if self.pending.exists():
                raise TeardownError("previous Colab allocation still pending")
            temp = self.pending.with_suffix(".part")
            with temp.open("w") as handle:
                handle.write(canonical(record))
                handle.flush()
                os.fsync(handle.fileno())
            temp.replace(self.pending)
            sync_dir(self.pending.parent)
            self.started = time.monotonic()
            # Conservative initial envelope until the server reports a rate.
            self.deadline = self.started + min(720., self.cap * 3600 / 40 * .8)
        limit = 120.
        if self.deadline is not None and verb not in ("stop", "sessions", "usage"):
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise colab.ColabError("GPU wall budget exhausted")
            limit = min(300. if verb in ("new", "exec") else 150., left)
        proc = self.runner(cmd, **kwargs, timeout=limit, stdin=subprocess.DEVNULL)
        if verb == "new" and proc.returncode == 0:
            probe = self.runner([*cmd[:5], "usage"], **kwargs, timeout=90, stdin=subprocess.DEVNULL)
            if probe.returncode:
                raise colab.ColabError("could not check running GPU rate")
            self.rate, count = _usage(probe.stdout)
            if count != 1 or self.rate <= 0 or not math.isfinite(self.rate):
                raise colab.ColabError("unconfirmed T4 assignment or rate")
            # Keep at least 120 s for teardown. Never extend the original deadline.
            self.deadline = min(self.deadline, self.started + self.cap * 3600 / self.rate - 120.)
            if self.deadline <= time.monotonic():
                raise colab.ColabError("reported burn rate exceeds time budget")
        if verb == "stop":
            self.stopped = True
        return proc


def recover(pending, runner=subprocess.run):
    """On restart, stop only our own isolated assignment and require server confirmation."""
    if not pending.exists():
        return
    record = json.loads(pending.read_text())
    config = Path(record["config"])
    binary = colab.find_colab_bin()
    if not binary:
        raise TeardownError(f"colab unavailable, inspect {pending}")
    auth = record["auth"]
    cmd = [binary, "--config", str(config), "--auth", auth]
    try:
        def bounded(args, **kw):
            return runner(args, **kw, timeout=120, stdin=subprocess.DEVNULL)
        def clear():
            return colab.check_active_sessions(auth=auth, colab_bin=binary, session_config=config,
                                               runner=bounded)[0]
        if not clear():
            bounded([*cmd, "stop", "-s", record["session"]], capture_output=True, text=True)
            if not clear():
                raise TeardownError(f"Colab shutdown not confirmed, inspect {pending}")
    except (OSError, subprocess.SubprocessError, colab.ColabError) as exc:
        raise TeardownError(f"cannot verify Colab shutdown, inspect {pending}") from exc
    pending.unlink()
    sync_dir(pending.parent)


def recover_interrupted(*, runner=subprocess.run, lock_root=None):
    """Handle a previous interruption even if the source or delivery is now missing."""
    root = lock_root or Path.home() / ".cache/music-restoration"
    pending = root / "colab-pending.json"
    if not pending.exists():
        return
    try:
        with exclusive(root / "colab.lock"):
            recover(pending, runner)
    except LeaseBusy:
        # A live owner is responsible for teardown. A second job can use CPU.
        return


def run_neural(state: State, scope: str, source: Path, output: Path, cap: int, *,
               runner=subprocess.run, lock_root=None) -> dict:
    """Return a verified optional candidate or an explicit CPU fallback reason."""
    if type(cap) is not int or not 0 <= cap <= MAX_CU_MICRO:
        raise ValueError("CU limit must be in [0, 10]")
    if cap < 4_000_000:
        return {"status": "cpu", "reason": "disabled_or_inadequate_teardown_reserve"}
    lock_root = lock_root or Path.home() / ".cache/music-restoration"
    try:
        with exclusive(lock_root / "colab.lock"):
            return _run_locked(state, scope, source, output, cap, runner, lock_root)
    except LeaseBusy:
        return {"status": "cpu", "reason": "colab_busy"}


def _run_locked(state, scope, source, output, cap, runner, lock_root):
    pending = lock_root / "colab-pending.json"
    recover(pending, runner)
    try:
        auth = colab.resolve_colab_auth("auto")
    except colab.ColabError:
        return {"status": "cpu", "reason": "colab_auth_unavailable"}
    if auth == "oauth2" and not (Path.home() / ".config/colab-cli/token.json").is_file():
        return {"status": "cpu", "reason": "colab_auth_unavailable"}
    guard = _BoundedRunner(pending, cap, runner)
    try:
        if not colab.check_active_sessions(auth=auth, runner=guard)[0]:
            return {"status": "cpu", "reason": "colab_busy"}
        balance = colab.query_compute_units(auth=auth, runner=guard)
        if balance < cap / 1e6:
            return {"status": "cpu", "reason": "low_balance"}
    except (colab.ColabError, OSError, subprocess.SubprocessError):
        return {"status": "cpu", "reason": "colab_preflight_failed"}
    try:
        prior = state.reserve(scope, "CU", REQUEST, cap, cap)
    except BudgetExceeded:
        return {"status": "cpu", "reason": "cu_exhausted"}
    if prior is not None:
        if prior["status"] == "gpu" and all(
                (output / k).is_file() and sha256_file(output / k) == v
                for k, v in prior["files"].items()):
            return prior
        return {"status": "cpu", "reason": "no_second_allocation"}
    config = colab.ColabJobConfig(
        input_path=source, out_dir=output, task="neural_declip", gpu="T4", auth=auth,
        session=f"mr4-{fingerprint(scope)[:12]}", timeout_s=240, min_cu=cap / 1e6,
        extra_options={"self_supervised": True}, session_root=lock_root)
    used = None
    try:
        result = colab.run_colab_job(config, runner=guard)
        if not result.sessions_clean_after:
            raise colab.ColabError("missing teardown confirmation")
        pending.unlink(missing_ok=True)
        sync_dir(lock_root)
        manifest = result.manifest
        spent = max(0., manifest["cu_delta"])
        # A zero balance delta can be delayed accounting. Leave its entire
        # reservation in force instead of claiming a free GPU allocation.
        used = math.ceil(spent * 1e6) if spent else None
        metadata = manifest["colab_metadata"]
        if not metadata["cuda_available"] or (used is not None and used > cap):
            raise colab.ColabError("invalid GPU result or accounting")
        report = {"status": "gpu", "cu_delta": spent, "session_stopped": True,
                  "rate_cu_per_hour": guard.rate, "gpu_name": metadata["gpu_name"],
                  "tracks": metadata["tracks"], "gain_db": metadata["album_headroom"]["album_gain_db"],
                  "files": {r["output_name"]: r["output_sha256"] for r in metadata["tracks"].values()}}
    except (OSError, colab.ColabError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        report = {"status": "cpu", "reason": type(exc).__name__, "stages": guard.history}
    finally:
        recover(pending, runner)
    state.settle(scope, "CU", REQUEST, used, report)
    return report
