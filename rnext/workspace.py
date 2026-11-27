"""Working area for restoration data: unified paths and a storage budget."""
import os
import subprocess
from pathlib import Path

import json


class WorkspaceError(RuntimeError):
    pass


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg = repo_root() / "config" / "workspace.json"
    work_dir = os.environ.get("MR_WORK_DIR")
    if cfg.is_file():
        conf = json.loads(cfg.read_text(encoding="utf-8"))
    elif work_dir:
        conf = {"budget_bytes": 40 * 1024**3,
                "dirs": {k: k for k in ("inbox", "work", "restored", "masters", "reports")}}
    else:
        raise WorkspaceError(
            "copy config/workspace.example.json to config/workspace.json and set data_root"
        )
    if work_dir:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    env_root = work_dir or os.environ.get("RESTORE_DATA_ROOT")
    if env_root:
        conf["data_root"] = env_root
    root = Path(conf["data_root"])
    if not root.is_dir():
        raise WorkspaceError(f"data_root is missing: {root}")
    return conf


def data_root() -> Path:
    return Path(load_config()["data_root"])


def dir_of(kind: str) -> Path:
    kind = (kind or "").strip().lower()
    dirs = load_config()["dirs"]
    if kind not in dirs:
        raise WorkspaceError(f"unknown workspace dir: {kind}")
    p = data_root() / dirs[kind]
    p.mkdir(parents=True, exist_ok=True)
    return p


def usage_bytes() -> int:
    """Actual bytes occupied under data_root (du -sb)."""
    out = subprocess.run(
        ["du", "-sb", "--apparent-size", str(data_root())],
        capture_output=True, text=True, check=True,
    ).stdout.split()[0]
    return int(out)


def budget_bytes() -> int:
    return int(load_config()["budget_bytes"])


def remaining_bytes() -> int:
    return budget_bytes() - usage_bytes()


def assert_budget(need_bytes: int = 0) -> None:
    rem = remaining_bytes()
    if rem <= 0 or rem < need_bytes:
        raise WorkspaceError(
            f"budget exceeded: need {need_bytes}, remaining {rem}"
        )
