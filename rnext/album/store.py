"""Crash recovery for album work and conservative, integer-unit spend accounting."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Callable, Iterator

from rnext.cloud.metrics import sha256_file

STAGES = ("discover_and_rank_editions", "forensic_diagnose_per_track", "tune_and_restore",
          "dsp_and_native_audio_qa_gate", "tag_hires_cover_synced_lyrics", "atomic_deliver")


def canonical(obj) -> str:
    """Return deterministic, strict JSON suitable for both cache keys and manifests."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def fingerprint(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


class LeaseBusy(RuntimeError):
    """Another live process holds the exclusive lock."""


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Use a kernel lease. A dead PID never needs a stale-lock override."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LeaseBusy(f"already running ({path.name})") from exc
        yield


def sync_dir(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def inventory(root: Path, *, sync=False) -> dict[str, str]:
    """Digest an artifact tree, rejecting links and non-regular files."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected an ordinary artifact directory")
    files = {}
    directories = [root]
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in staged album: {path.name}")
        if path.is_dir():
            directories.append(path)
            continue
        if not path.is_file():
            raise ValueError(f"invalid album artifact: {path.name}")
        files[path.relative_to(root).as_posix()] = sha256_file(path)
        if sync:
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    if sync:
        for directory in reversed(directories):
            sync_dir(directory)
    return files


@dataclass(frozen=True)
class Artifact:
    path: Path
    data: dict
    files: dict[str, str]

    @property
    def digest(self):
        return fingerprint([self.data, self.files])


class BudgetExceeded(RuntimeError):
    """A spend reservation cannot fit under this run's cap."""


class State:
    """The database names immutable results. Each result has its own commit marker.

    A crash after the directory rename but before committing SQLite is recovered
    from the marker. A lost external response retains its entire reservation.
    """
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.db = sqlite3.connect(self.root / "state.sqlite3", timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
              id TEXT PRIMARY KEY, config TEXT NOT NULL, status TEXT NOT NULL,
              updated INTEGER NOT NULL, result TEXT);
            CREATE TABLE IF NOT EXISTS bindings (
              job TEXT, name TEXT, digest TEXT NOT NULL, PRIMARY KEY(job, name));
            CREATE TABLE IF NOT EXISTS steps (
              job TEXT, stage TEXT, unit TEXT, signature TEXT, status TEXT,
              attempts INTEGER NOT NULL, receipt TEXT, error TEXT,
              PRIMARY KEY(job, stage, unit));
            CREATE TABLE IF NOT EXISTS ledger (
              scope TEXT, currency TEXT, request TEXT, reserved INTEGER CHECK(reserved>0),
              used INTEGER CHECK(used>=0), result TEXT,
              PRIMARY KEY(scope, currency, request));
        """)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.db.close()

    def _status(self, job, recorded):
        """A process killed without cleanup leaves a row but releases the kernel lock."""
        if recorded != "running":
            return recorded
        try:
            with exclusive(self.root / f"{job}.lock"):
                # The original writer might have finished since the first read.
                current, = self.db.execute("SELECT status FROM jobs WHERE id=?", (job,)).fetchone()
                return "interrupted" if current == "running" else current
        except LeaseBusy:
            return "running"

    def jobs(self):
        """Summarize saved work without exposing settings or embedded responses."""
        rows = self.db.execute("""SELECT j.id,j.config,j.status,
              count(CASE WHEN s.status='done' THEN 1 END),count(s.unit),coalesce(sum(s.attempts),0)
              FROM jobs AS j LEFT JOIN steps AS s ON j.id=s.job
              GROUP BY j.id ORDER BY j.updated DESC""")
        results = []
        for job, config, recorded, done, total, attempts in rows:
            status = self._status(job, recorded)
            unfinished = self.db.execute(
                "SELECT stage,unit,status,attempts,error FROM steps WHERE job=? AND status!='done' ORDER BY rowid",
                (job,))
            pending = [{"stage": stage, "unit": unit, "attempts": count, "error": error,
                        "status": "interrupted" if status == "interrupted" and state == "running" else state}
                       for stage, unit, state, count, error in unfinished]
            results.append({"job": job, "name": json.loads(config).get("name"), "status": status,
                            "complete": done, "checkpoints": total, "attempts": attempts, "pending": pending,
                            "exposure_micro": {k: self.exposure(job, k) for k in ("USD", "CU")},
                            "spend_or_reserved_micro": {k: self.spent(job, k) for k in ("USD", "CU")}})
        return results

    def config(self, job=None) -> dict:
        row = self.db.execute(
            "SELECT config FROM jobs WHERE id=? OR ? IS NULL ORDER BY updated DESC LIMIT 1",
            (job, job)).fetchone()
        if row is None:
            raise ValueError("no matching job to resume")
        return json.loads(row[0])

    @contextmanager
    def run(self, config: dict) -> Iterator[str]:
        """Admit one writer for this immutable request, automatically recovering on restart."""
        import time
        job = fingerprint(config)[:24]
        with exclusive(self.root / f"{job}.lock"):
            with self.db:
                self.db.execute("""INSERT INTO jobs VALUES (?, ?, 'running', ?, NULL)
                    ON CONFLICT(id) DO UPDATE SET status='running',updated=excluded.updated""",
                                (job, canonical(config), time.time_ns()))
            try:
                yield job
            except BaseException:
                with self.db:
                    self.db.execute("UPDATE jobs SET status='interrupted' WHERE id=?", (job,))
                raise

    def finish(self, job: str, result: dict):
        with self.db:
            self.db.execute("UPDATE jobs SET status='done',result=? WHERE id=?",
                            (canonical(result), job))

    def recorded_bundle(self, job: str, *, finished=False) -> Artifact | None:
        """Read the saved publication manifest. Callers still verify the files they use."""
        row = self.db.execute(
            """SELECT s.signature, s.receipt, j.status FROM steps s JOIN jobs j ON j.id=s.job
               WHERE s.job=? AND s.stage=? AND s.unit='bundle' AND s.status='done'""",
            (job, STAGES[-1])).fetchone()
        if row is None or (finished and row[2] != "done"):
            return None
        signature, raw, _ = row
        receipt = json.loads(raw)
        if (not re.fullmatch(r"[0-9a-f]{24}", job) or not re.fullmatch(r"[0-9a-f]{64}", signature)
                or receipt["signature"] != signature):
            raise ValueError("invalid bundle signature")
        return Artifact(self.root / job / STAGES[-1] / signature / "artifacts",
                        receipt["data"], receipt["files"])

    def pin(self, job: str, name: str, identity):
        """Bind a mutable external identity before spending or writing to it."""
        digest = fingerprint(identity)
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO bindings VALUES(?,?,?)", (job, name, digest))
            stored, = self.db.execute("SELECT digest FROM bindings WHERE job=? AND name=?",
                                      (job, name)).fetchone()
            if digest != stored:
                raise ValueError(f"{name} changed since this job started")

    def step(self, job: str, stage: str, unit: str, inputs, work: Callable[[Path], dict],
             *, valid: Callable[[Artifact], bool] | None = None, resume_transfer=False) -> Artifact:
        """Commit one pure task, or an externally idempotent operation, per dependency set."""
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage}")
        if resume_transfer and stage != STAGES[0]:
            raise ValueError("partial files may only be reused by verified intake transfers")
        signature = fingerprint([stage, unit, inputs])
        parent = self.root / job / stage
        parent.mkdir(parents=True, exist_ok=True)
        target = parent / signature
        temp = parent / (signature + ".part")
        key = (job, stage, unit)
        row = self.db.execute(
            "SELECT receipt,status FROM steps WHERE job=? AND stage=? AND unit=? AND signature=?",
            (*key, signature)).fetchone()
        # A committed marker can precede the directory rename or follow it.
        # Reconcile both sides of the cut before deciding to rerun any work.
        for staged in (target, temp):
            if staged.is_symlink():
                raise ValueError("symlink in checkpoint")
            receipt = staged / "commit.json"
            if not receipt.is_file() or receipt.is_symlink():
                continue
            try:
                raw = receipt.read_text(encoding="utf-8")
                data = json.loads(raw)
                artifact = Artifact(staged / "artifacts", data["data"], data["files"])
                intact = (data["signature"] == signature and (not row or not row[0] or row[0] == raw)
                          and artifact.path.is_dir() and artifact.files == inventory(artifact.path))
            except (ValueError, TypeError, KeyError):
                intact = False
            if intact and (valid is None or valid(artifact)):
                if staged == temp:
                    if target.exists():
                        shutil.rmtree(target)
                    temp.rename(target)
                    sync_dir(parent)
                    artifact = Artifact(target / "artifacts", artifact.data, artifact.files)
                if not row or row[1] != "done" or row[0] != raw:
                    self._complete(key, signature, raw)
                return artifact
        scratch = temp / "artifacts"
        # Interrupted downloads can retain verified files or torrent pieces.
        # Reuse only this request's private scratch space, never a bad commit.
        keep = (resume_transfer and row and row[1] in ("running", "failed") and
                scratch.is_dir() and not (temp / "commit.json").exists())
        if keep:
            inventory(temp)  # refuse symlinks and devices before resuming
        if target.exists():
            shutil.rmtree(target)
        if temp.exists() and not keep:
            shutil.rmtree(temp)
        scratch.mkdir(parents=True, exist_ok=bool(keep))
        with self.db:
            self.db.execute("""INSERT INTO steps VALUES (?,?,?,?,'running',1,NULL,NULL)
                ON CONFLICT(job,stage,unit) DO UPDATE SET status='running',attempts=attempts+1,
                signature=excluded.signature,receipt=NULL,error=NULL""", (*key, signature))
        try:
            result = work(scratch)
            files = inventory(scratch, sync=True)
            raw = canonical(dict(signature=signature, data=result, files=files))
            with (temp / "commit.json").open("w", encoding="utf-8") as handle:
                handle.write(raw)
                handle.flush()
                os.fsync(handle.fileno())
            sync_dir(temp)
            temp.rename(target)
            sync_dir(parent)
            self._complete(key, signature, raw)
            return Artifact(target / "artifacts", json.loads(raw)["data"], files)
        except BaseException as exc:
            with self.db:
                self.db.execute("UPDATE steps SET status='failed',error=? "
                                "WHERE job=? AND stage=? AND unit=?", (type(exc).__name__, *key))
            raise

    def _complete(self, key, signature, raw):
        with self.db:
            self.db.execute("""INSERT INTO steps VALUES (?,?,?,?,'done',1,?,NULL)
                ON CONFLICT(job,stage,unit) DO UPDATE SET status='done',receipt=excluded.receipt,
                signature=excluded.signature,error=NULL""", (*key, signature, raw))

    def spent(self, scope, currency):
        """Count metered charges and unresolved reservations in millionths of the unit."""
        return self.db.execute("SELECT coalesce(sum(coalesce(used,reserved)),0) FROM ledger "
                               "WHERE scope=? AND currency=?", (scope, currency)).fetchone()[0]

    def exposure(self, scope, currency):
        """Hard authorization limit. Never recycle unused or delayed billing estimates."""
        return self.db.execute("SELECT coalesce(sum(max(reserved,coalesce(used,0))),0) FROM ledger "
                               "WHERE scope=? AND currency=?", (scope, currency)).fetchone()[0]

    def answers(self, scope, currency):
        """Return terminal and uncertain outcomes without acquiring a new reservation."""
        rows = self.db.execute("SELECT request,result FROM ledger WHERE scope=? AND currency=?",
                               (scope, currency))
        return {request: json.loads(raw) if raw else {"status": "unknown_after_interruption"}
                for request, raw in rows}

    def reserve(self, scope: str, currency: str, request: str, maximum: int, cap: int) -> dict | None:
        """Return a prior answer if known. None alone authorizes one new outbound request."""
        if type(cap) is not int or type(maximum) is not int or cap < 0 or maximum <= 0:
            raise ValueError("invalid integer spend limit")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            key = (scope, currency, request)
            row = self.db.execute("SELECT result FROM ledger WHERE scope=? AND currency=? AND request=?",
                                  key).fetchone()
            if row:
                return json.loads(row[0]) if row[0] else {"status": "unknown_after_interruption"}
            if self.exposure(scope, currency) + maximum > cap:
                raise BudgetExceeded(f"{currency} reservation exceeds limit")
            self.db.execute("INSERT INTO ledger VALUES (?,?,?,?,NULL,NULL)", (*key, maximum))
        return None

    def settle(self, scope: str, currency: str, request: str, used: int | None, result: dict):
        """Persist a terminal answer atomically with usage. Unknown usage remains fully charged."""
        if used is not None and (type(used) is not int or used < 0):
            raise ValueError("invalid ledger charge")
        with self.db:
            changed = self.db.execute(
                "UPDATE ledger SET used=?,result=? WHERE scope=? AND currency=? AND request=? "
                "AND result IS NULL", (used, canonical(result), scope, currency, request))
            if changed.rowcount != 1:
                raise ValueError("missing or already settled reservation")
