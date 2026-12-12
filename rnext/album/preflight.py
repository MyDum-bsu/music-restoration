"""Read-only checks for the album workflow. No allocation, transfer, or paid request."""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import shutil
import subprocess

from rnext import workspace


def state_root():
    """Keep the SQLite WAL and private work on a local POSIX volume."""
    location = os.getenv("MR_STATE_DIR")
    if location:
        return Path(location).expanduser().absolute()
    return Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local/state")) / "music-restoration/v4"


def library_root(kind):
    """Respect the configured workspace, including installations predating album directories."""
    try:
        conf = workspace.load_config()
    except workspace.WorkspaceError:
        if (workspace.repo_root() / "config/workspace.json").is_file():
            raise
        location = os.getenv("RESTORE_DATA_ROOT")
        if location:
            return Path(location).expanduser() / kind
        return Path.home() / "Music" / ("Restored" if kind == "restored" else "")
    return Path(conf["data_root"]) / conf["dirs"].get(kind, kind)


def _cli(name):
    binary = shutil.which(name)
    if not binary:
        raise FileNotFoundError(name)
    proc = subprocess.run([binary, "-version"], timeout=15, capture_output=True,
                          stdin=subprocess.DEVNULL, text=True, check=True)
    return proc.stdout.splitlines()[0].split(" Copyright")[0]


def _meters():
    """Check the actual FFmpeg filter build before any uploads or paid review."""
    import numpy as np

    from rnext.album import peaks
    from rnext.dsp.contour import true_peak_dbfs

    x = np.zeros((4800, 2), dtype="f")
    x[-24, 1] = .5
    values = peaks.measure(x, 48000, true_peak_dbfs(x, 48000), timeout=15)
    if not all(-6.1 < db < -5.9 for db in values.values()):
        raise ValueError("peak meter calibration failed")
    return peaks.POLICY


def _account():
    from rnext.album.delivery import Drive
    client = Drive()
    return {**client.account(), "base": client.base}


def _key():
    from rnext.album.critic import api_key
    api_key()
    return "key readable, provider quota untested"


def _colab():
    from rnext.cloud import colab_runner as colab
    auth = colab.resolve_colab_auth("auto")
    if auth == "oauth2" and not (Path.home() / ".config/colab-cli/token.json").is_file():
        raise FileNotFoundError("no Colab token")

    def bounded(cmd, **kw):
        return subprocess.run(cmd, timeout=25, stdin=subprocess.DEVNULL, **kw)

    free, _ = colab.check_active_sessions(auth=auth, runner=bounded)
    return "authenticated and idle" if free else "busy or unrecognized sessions, CPU fallback"


def _phone():
    from rnext.album.delivery import Phone
    Phone()
    return "one authorized device"


def doctor(*, offline=False, drive=True):
    """Report required readiness separately from optional GPU, tracker and handset support."""
    checks = []

    def check(name, fn, *, required=True, skipped=False):
        if skipped:
            status, detail = "skipped", "disabled"
        else:
            try:
                detail = fn()
                status = "ok"
            except Exception as exc:
                # Never surface CLI stderr, token paths, key contents or auth responses.
                detail, status = type(exc).__name__, "error" if required else "unavailable"
        checks.append({"name": name, "status": status, "detail": detail})

    for name in ("ffmpeg", "ffprobe"):
        check(name, lambda: _cli(name))
    for name in ("numpy", "scipy", "mutagen", "PIL", "matplotlib", "requests", "bs4"):
        check(name, lambda: getattr(importlib.import_module(name), "__version__", "installed"))
    check("album pipeline", lambda: importlib.import_module("rnext.album.pipeline").__name__)
    check("peak meters", _meters)
    check("openai-api.env", _key, skipped=offline)
    check("rclone gdrive:", _account, skipped=offline or not drive)
    check("colab", _colab, required=False, skipped=offline)
    check("adb", _phone, required=False, skipped=offline)
    return {"ready": all(c["status"] != "error" for c in checks), "checks": checks}
