"""Cloud GPU orchestration over ``colab`` CLI.

Design guarantees:
  - Strict ``dry_run`` mode: validates inputs and prints planned steps
    (large album transfers expand to bounded parts at execution time)
    without starting a Colab VM or spending Compute Units.
  - Hard auto-stop guarantee: ``run_colab_job`` stops the VM in a ``finally``
    block (checking ``colab stop`` exit code) and verifies via
    ``colab --auth <auth> sessions`` that the VM is gone. For album-capable jobs
    the server must report zero sessions, not just absence of our own endpoint.
  - Never deletes prior run artifacts in ``out_dir``: refuses to overwrite
    existing output audio or ``worker_report.json`` so previous results are safe.
  - Uploads ``rnext/features.py`` to ``/content/rnext_features.py`` so the GPU
    worker reuses the repository's single audio decoder (one-owner rule).
  - Requires a fresh ``worker_report.json`` with ``status == "ok"``,
    ``cuda_available is True``, and matching input/output SHA-256 hashes.
  - Uploads ONLY the explicit artifacts produced by the current run (restored
    audio, ``worker_report.json``, ``manifest.json``) — never arbitrary files
    sitting in ``out_dir``.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from zipfile import ZipFile

from rnext import features as F
from rnext.cloud.colab_worker import (
    ALBUM_TASKS,
    PACK_NAME,
    TRANSFER_BYTES,
    VALID_TASKS,
    join_transfer,
    render_worker_script,
    split_transfer,
    validate_task_options,
)
from rnext.cloud.drive import DriveTransferResult, build_remote_uri, upload_path
from rnext.cloud.metrics import (
    build_manifest,
    measure_audio_file,
    sha256_file,
    write_manifest,
)

VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
VALID_AUTHS = ("adc", "oauth2", "auto")
DEFAULT_GPU = "L4"
DEFAULT_AUTH = "adc"
SUPPORTED_AUDIO_EXT = {".wav", ".flac", ".aiff", ".mp3", ".m4a", ".ogg", ".opus"}
_UNLABELLED_SESSION_RE = re.compile(r"(?:^|\s|\|)\[?\?\]?(?:\s|\||$)", re.MULTILINE)
_CU_BALANCE_RE = re.compile(r"Current balance:\s*(\d+(?:\.\d+)?)\s*compute units")


class ColabError(RuntimeError):
    """Raised when Colab configuration, execution, verification, or teardown fails."""


def resolve_colab_auth(auth: str, *, token_path: Path | None = None) -> str:
    """Resolve ``auth`` to a concrete ``colab`` CLI strategy (``adc`` or ``oauth2``).

    Explicit ``adc``/``oauth2`` pass through unchanged. ``"auto"`` first honors the
    ``MR_COLAB_AUTH`` environment override (when set to a valid concrete strategy),
    then selects ``oauth2`` when the colab-cli OAuth token cache file exists, and
    otherwise falls back to ``adc``. Only the token file's existence is checked —
    its contents are never read, parsed, or logged.
    """
    if auth not in VALID_AUTHS:
        raise ColabError(f"unsupported auth strategy {auth!r}; expected one of {VALID_AUTHS}")
    if auth != "auto":
        return auth
    env = os.environ.get("MR_COLAB_AUTH", "").strip()
    if env and env != "auto":
        if env not in VALID_AUTHS:
            raise ColabError(f"invalid MR_COLAB_AUTH value {env!r}; expected one of {VALID_AUTHS}")
        return env
    path = token_path if token_path is not None else (Path.home() / ".config" / "colab-cli" / "token.json")
    return "oauth2" if path.is_file() else "adc"


def query_compute_units(
    *,
    auth: str = DEFAULT_AUTH,
    colab_bin: str | None = None,
    session_config: Path | None = None,
    runner: Any = subprocess.run,
) -> float:
    """Return the account compute-unit balance parsed from ``colab usage`` stdout.

    Headless OS keyring warnings on stderr are ignored: only stdout is parsed.
    """
    bin_path = find_colab_bin(colab_bin)
    if not bin_path:
        raise ColabError("colab CLI not found")
    cmd = [bin_path]
    if session_config is not None:
        cmd.extend(["--config", str(session_config)])
    cmd.extend(["--auth", resolve_colab_auth(auth), "usage"])
    proc = runner(cmd, capture_output=True, text=True)
    if int(proc.returncode) != 0:
        stderr = (getattr(proc, "stderr", "") or "")[-400:]
        raise ColabError(f"colab usage failed (exit {proc.returncode}): {stderr}")
    stdout = getattr(proc, "stdout", "") or ""
    match = _CU_BALANCE_RE.search(stdout)
    if not match:
        raise ColabError(f"could not parse compute-unit balance from colab usage stdout: {stdout[-200:]!r}")
    return float(match.group(1))


@dataclass(frozen=True)
class ColabJobConfig:
    """One track, or a flat directory of album tracks for an album-capable task."""

    input_path: Path
    out_dir: Path
    task: str = "gpu_smoke"
    gpu: str = DEFAULT_GPU
    auth: str = DEFAULT_AUTH
    session: str | None = None
    timeout_s: float = 600.0
    high_mem: bool = False
    keep_session: bool = False
    dry_run: bool = False
    drive_subpath: str | None = None
    drive_remote_base: str | None = None
    colab_bin: str | None = None
    rclone_bin: str | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)
    min_cu: float | None = None
    arena_release: dict[str, Any] | None = None
    session_root: Path | None = None


@dataclass(frozen=True)
class ColabPlanStep:
    """Single planned CLI step in a Colab GPU job."""

    stage: str
    cmd: list[str]
    always: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "command": shlex.join(self.cmd),
            "always": self.always,
        }


@dataclass(frozen=True)
class ColabJobPlan:
    """Validated, deterministic execution plan for a Colab GPU job."""

    task: str
    gpu: str
    auth: str
    session: str
    input_path: str
    output_filename: str | None
    tracks: tuple[tuple[Path, str], ...]
    out_dir: str
    worker_script_path: str
    session_state_path: str
    steps: list[ColabPlanStep]
    post_check_cmd: list[str]
    drive_subpath: str | None = None
    keep_session: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "gpu": self.gpu,
            "auth": self.auth,
            "session": self.session,
            "input_name": Path(self.input_path).name,
            "output_filename": self.output_filename,
            "tracks": [{"input": p.name, "output": name} for p, name in self.tracks],
            "out_dir": self.out_dir,
            "keep_session": self.keep_session,
            "drive_subpath": self.drive_subpath,
            "steps": [step.to_dict() for step in self.steps],
            "post_check_command": shlex.join(self.post_check_cmd),
        }


@dataclass(frozen=True)
class ColabJobResult:
    """Result of a Colab GPU job (or dry-run plan)."""

    executed: bool
    dry_run: bool
    plan: ColabJobPlan
    returncode: int = 0
    output_audio_path: str | None = None
    manifest_path: str | None = None
    manifest: dict[str, Any] | None = None
    sessions_clean_after: bool | None = None
    drive_transfers: list[DriveTransferResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed": self.executed,
            "dry_run": self.dry_run,
            "returncode": self.returncode,
            "plan": self.plan.to_dict(),
            "output_audio_name": Path(self.output_audio_path).name if self.output_audio_path else None,
            "manifest_path": self.manifest_path,
            "sessions_clean_after": self.sessions_clean_after,
            "drive_transfers": [t.to_dict() for t in self.drive_transfers],
            "manifest": self.manifest,
        }


def find_colab_bin(explicit: str | None = None) -> str | None:
    """Locate the ``colab`` CLI binary without hardcoded machine paths."""
    if explicit:
        p = Path(explicit).expanduser()
        return str(p) if p.is_file() else None
    env_bin = os.environ.get("MR_COLAB_BIN", "").strip()
    if env_bin:
        p = Path(env_bin).expanduser()
        return str(p) if p.is_file() else None
    found = shutil.which("colab")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "colab"
    if local_bin.is_file():
        return str(local_bin)
    return None


def _features_module_path() -> Path:
    path = Path(__file__).resolve().parents[1] / "features.py"
    if not path.is_file():
        raise ColabError(f"rnext/features.py not found at expected location: {path}")
    return path


def _sanitize_session_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw).strip("-")
    if not cleaned:
        raise ColabError(f"invalid Colab session name: {raw!r}")
    return cleaned[:32]


def build_colab_job_plan(config: ColabJobConfig) -> ColabJobPlan:
    """Validate ``config`` and construct the exact ``colab`` session execution plan."""
    if config.task not in VALID_TASKS:
        raise ColabError(f"unsupported task {config.task!r}; expected one of {VALID_TASKS}")
    if config.gpu not in VALID_GPUS:
        raise ColabError(f"unsupported GPU {config.gpu!r}; expected one of {VALID_GPUS}")
    if config.auth not in VALID_AUTHS:
        raise ColabError(f"unsupported auth strategy {config.auth!r}; expected one of {VALID_AUTHS}")
    validate_task_options(config.task, config.extra_options)
    auth = resolve_colab_auth(config.auth)
    if config.timeout_s < 0:
        raise ColabError(f"timeout_s must be >= 0, got {config.timeout_s}")
    if config.min_cu is not None:
        if (isinstance(config.min_cu, bool) or type(config.min_cu) not in (int, float)
                or not math.isfinite(config.min_cu) or config.min_cu < 0):
            raise ColabError(f"min_cu must be a finite non-negative number, got {config.min_cu!r}")

    input_path = Path(config.input_path).expanduser().resolve()
    album_job = config.task in ALBUM_TASKS
    if album_job and config.keep_session:
        raise ColabError('album restoration requires verified teardown')
    if input_path.is_dir() and album_job:
        inputs = sorted(p for p in input_path.iterdir() if p.suffix.lower() in SUPPORTED_AUDIO_EXT)
        if not inputs:
            raise ColabError(f'empty audio album: {input_path}')
        tracks = tuple((p, p.with_suffix('.flac').name) for p in inputs)
        if len({name.casefold() for _, name in tracks}) != len(tracks):
            raise ColabError('conflicting album output names')
        output_filename = None
    else:
        output_filename = f'{input_path.stem}_{config.task}.flac'
        tracks = ((input_path, output_filename),)
    for path, _ in tracks:
        if not path.is_file() or path.is_symlink():
            raise ColabError(f'input audio file not found or unsafe: {path}')
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXT:
            raise ColabError(f'unsupported audio extension: {path.suffix!r}')

    if config.drive_subpath:
        build_remote_uri(config.drive_subpath, remote_base=config.drive_remote_base)

    out_dir = Path(config.out_dir).expanduser().resolve()
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")
    run_nonce = secrets.token_hex(4)
    session = _sanitize_session_name(
        config.session or f"mr-{config.task[:6]}-{ts}-{run_nonce[:6]}"
    )
    worker_script_path = out_dir / f"_mr_colab_worker_{config.task}.py"
    # Store Colab CLI session state (which contains VM access tokens) OUTSIDE
    # out_dir in a per-run private directory so Drive sync never touches it and
    # parallel runs with identical --out-dir/--session never share state.
    if config.dry_run:
        session_state_path = Path(tempfile.gettempdir()) / f"mr-colab-state-{run_nonce}" / "sessions.json"
    else:
        if config.session_root is not None and config.session_root.resolve().is_relative_to(out_dir):
            raise ColabError("keep private Colab state outside the delivery directory")
        state_dir = Path(tempfile.mkdtemp(prefix=f"mr-colab-state-{run_nonce}-", dir=config.session_root))
        session_state_path = state_dir / "sessions.json"
    features_path = _features_module_path()

    colab_bin = find_colab_bin(config.colab_bin)
    if not config.dry_run and not colab_bin:
        shutil.rmtree(session_state_path.parent, ignore_errors=True)
        raise ColabError(
            "colab CLI not found (checked --colab-bin, MR_COLAB_BIN, PATH, ~/.local/bin/colab)"
        )
    base = [colab_bin or "colab", "--config", str(session_state_path), "--auth", auth]

    new_cmd = [*base, "new", "--session", session, "--gpu", config.gpu]
    if config.high_mem:
        new_cmd.append("--high-mem")

    steps: list[ColabPlanStep] = [
        ColabPlanStep(stage="create_session", cmd=new_cmd),
        ColabPlanStep(
            stage="upload_features",
            cmd=[*base, "upload", "-s", session, str(features_path), "/content/rnext_features.py"],
        ),
        ColabPlanStep(
            stage="upload_album" if album_job else "upload_input",
            cmd=[*base, "upload", "-s", session,
                 str(session_state_path.parent / 'transfer' / PACK_NAME if album_job else input_path),
                 f"/content/{PACK_NAME if album_job else input_path.name}"],
        ),
        ColabPlanStep(
            stage="exec_worker",
            cmd=[
                *base,
                "exec",
                "-s",
                session,
                "-f",
                str(worker_script_path),
                "--timeout",
                str(config.timeout_s),
            ],
        ),
    ]
    download = [*base, 'download', '-s', session]
    audio = [ColabPlanStep('download_audio', [*download, f'/content/mr_out/{name}', str(out_dir / name)])
             for _, name in tracks]
    report = ColabPlanStep('download_report', [*download, '/content/mr_out/worker_report.json',
                                               str(out_dir / 'worker_report.json')])
    # Packed-worker reports describe the size (and thus number of parts) of each FLAC.
    steps.extend([report, *audio] if album_job else [*audio, report])
    if not config.keep_session:
        steps.append(
            ColabPlanStep(
                stage="stop_session",
                cmd=[*base, "stop", "-s", session],
                always=True,
            )
        )

    post_check_cmd = [*base, "sessions"]

    return ColabJobPlan(
        task=config.task,
        gpu=config.gpu,
        auth=auth,
        session=session,
        input_path=str(input_path),
        output_filename=output_filename,
        tracks=tracks,
        out_dir=str(out_dir),
        worker_script_path=str(worker_script_path),
        session_state_path=str(session_state_path),
        steps=steps,
        post_check_cmd=post_check_cmd,
        drive_subpath=config.drive_subpath,
        keep_session=config.keep_session,
    )


def check_active_sessions(
    *,
    auth: str = DEFAULT_AUTH,
    colab_bin: str | None = None,
    session_config: Path | None = None,
    runner: Any = subprocess.run,
) -> tuple[bool, str]:
    """Query ``colab --auth <auth> sessions`` and return ``(no_active_sessions, output)``.

    Raises ``ColabError`` if ``colab sessions`` returns a non-zero exit code.
    """
    bin_path = find_colab_bin(colab_bin)
    if not bin_path:
        raise ColabError("colab CLI not found")
    cmd = [bin_path]
    if session_config is not None:
        cmd.extend(["--config", str(session_config)])
    cmd.extend(["--auth", resolve_colab_auth(auth), "sessions"])
    proc = runner(cmd, capture_output=True, text=True)
    combined = ((getattr(proc, "stdout", "") or "") + "\n" + (getattr(proc, "stderr", "") or "")).strip()
    if int(proc.returncode) != 0:
        raise ColabError(f"colab sessions failed (exit {proc.returncode}): {combined[-400:]}")
    # Server-side session verification parses stdout only: headless OS keyring
    # warnings on stderr must never affect presence/absence decisions.
    stdout = (getattr(proc, "stdout", "") or "").strip()
    # The CLI writes version notices to stdout, even for authenticated sessions.
    # Ignore only these known banners. Any extra assignment still fails closed.
    notices = ("[colab] A new version of Colab CLI is available:", "[colab] Run 'colab update'",
               "[colab] To silence this check,", "[colab] You can run 'colab update",
               "[colab] Run 'uv tool install")
    stdout = "\n".join(line.strip() for line in stdout.splitlines()
                       if line.strip() and not line.startswith(notices))
    no_active = bool(re.fullmatch(r'(?:\[colab\]\s*)?No active sessions(?: found on server)?\.?',
                                  stdout, re.IGNORECASE))
    return no_active, stdout


def _read_allocated_endpoint(session_config: Path, session: str) -> str | None:
    """Read the exact VM endpoint ID written by ``colab new`` into its isolated state file."""
    if not session_config.is_file():
        return None
    try:
        data = json.loads(session_config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    entry = data.get(session)
    if isinstance(entry, dict):
        ep = entry.get("endpoint")
        if isinstance(ep, str) and ep.strip():
            return ep.strip()
    return None


def _session_confirmed_absent(
    session: str,
    no_active: bool,
    output: str,
    *,
    endpoint_id: str | None = None,
) -> bool:
    """Confirm ``session`` (and its VM ``endpoint_id``) is absent from ``colab sessions``."""
    if no_active:
        return True
    if f"[{session}]" in output or session in output:
        return False
    if endpoint_id:
        # When we know the exact VM endpoint ID from the isolated --config file,
        # its absence confirms our VM is gone even if another parallel job has an
        # unlabelled `[?]` VM running in the same account.
        return endpoint_id not in output
    return not bool(_UNLABELLED_SESSION_RE.search(output))


def ensure_session_stopped(
    session: str,
    *,
    endpoint_id: str | None = None,
    session_config: Path | None = None,
    auth: str = DEFAULT_AUTH,
    colab_bin: str | None = None,
    runner: Any = subprocess.run,
) -> bool:
    """Confirm ``session`` (and ``endpoint_id``) is stopped; return ``False`` on CLI error or active VM."""
    bin_path = find_colab_bin(colab_bin)
    if not bin_path:
        return False
    try:
        auth = resolve_colab_auth(auth)
    except ColabError:
        return False
    try:
        no_active, text = check_active_sessions(
            auth=auth,
            colab_bin=bin_path,
            session_config=session_config,
            runner=runner,
        )
    except ColabError:
        return False
    if _session_confirmed_absent(session, no_active, text, endpoint_id=endpoint_id):
        return True
    stop_cmd = [bin_path]
    if session_config is not None:
        stop_cmd.extend(["--config", str(session_config)])
    stop_cmd.extend(["--auth", auth, "stop", "-s", session])
    stop_proc = runner(stop_cmd, capture_output=True, text=True)
    if int(stop_proc.returncode) != 0:
        return False
    try:
        no_active_after, text_after = check_active_sessions(
            auth=auth,
            colab_bin=bin_path,
            session_config=session_config,
            runner=runner,
        )
    except ColabError:
        return False
    return _session_confirmed_absent(session, no_active_after, text_after, endpoint_id=endpoint_id)


def _validate_worker_report(
    report: dict[str, Any],
    *,
    expected_task: str,
    input_sha256: str,
    output_sha256: str,
) -> None:
    if report.get("status") != "ok":
        raise ColabError(f"worker_report.json did not report status='ok': {report.get('status')!r}")
    if report.get("task") != expected_task:
        raise ColabError(
            f"worker_report.json task mismatch: expected {expected_task!r}, got {report.get('task')!r}"
        )
    if report.get("cuda_available") is not True:
        raise ColabError("worker_report.json reported cuda_available != True on a GPU job")
    if report.get("input_sha256") != input_sha256:
        raise ColabError(
            f"worker_report.json input_sha256 mismatch: expected {input_sha256}, got {report.get('input_sha256')}"
        )
    if report.get("output_sha256") != output_sha256:
        raise ColabError(
            f"worker_report.json output_sha256 mismatch: expected {output_sha256}, got {report.get('output_sha256')}"
        )


def _pack_album(pack_path, tracks):
    """Only ship the explicit audio set and Python DSP sources used on the VM."""
    package = _features_module_path().parent
    with ZipFile(pack_path, 'x') as pack:
        for module in (package / '__init__.py', package / 'features.py', *sorted((package / 'dsp').glob('*.py'))):
            pack.write(module, module.relative_to(package.parent))
        for source, _ in tracks:
            pack.write(source, 'audio/' + source.name)


def _run_step(plan, step, runner):
    proc = runner(step.cmd, capture_output=True, text=True)
    if proc.returncode:
        raise ColabError(
            f"Colab stage '{step.stage}' failed (exit {proc.returncode}) for session {plan.session} "
            f"(state --config {plan.session_state_path}): "
            f"stderr={(proc.stderr or '')[-800:]!r} stdout={(proc.stdout or '')[-400:]!r}"
        )


def _download_track(plan, step, size, scratch, runner):
    if type(size) is not int or size <= 0:
        raise ColabError('invalid output_bytes in album worker report')
    if size <= TRANSFER_BYTES:
        _run_step(plan, step, runner)
        return
    *base, remote, local = step.cmd
    parts = []
    for offset in range(0, size, TRANSFER_BYTES):
        suffix = f'.part{offset // TRANSFER_BYTES:06d}'
        part = scratch / (Path(local).name + suffix)
        _run_step(plan, ColabPlanStep(step.stage, [*base, remote + suffix, str(part)]), runner)
        if part.stat().st_size != min(TRANSFER_BYTES, size-offset):
            raise ColabError(f'incomplete download: {part.name}')
        parts.append(part)
    join_transfer(parts, Path(local))


def _read_report(path):
    try:
        report = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(report, dict):
            raise ValueError('expected an object')
        return report
    except (OSError, ValueError) as exc:
        raise ColabError(f'missing or invalid worker_report.json: {path}') from exc


def _stop_and_verify(plan, runner):
    state = Path(plan.session_state_path)
    check = dict(session_config=state, auth=plan.auth, colab_bin=plan.post_check_cmd[0], runner=runner)
    album_job = plan.task in ALBUM_TASKS
    endpoint = None if album_job else _read_allocated_endpoint(state, plan.session)
    stop_ok = False
    try:
        stop = next(s for s in plan.steps if s.stage == 'stop_session')
        stop_ok = runner(stop.cmd, capture_output=True, text=True).returncode == 0
    finally:
        # A stop timeout or nonzero exit must not bypass the server-side check.
        if album_job:
            try:
                clean, _ = check_active_sessions(**check)
            except (OSError, ColabError, subprocess.SubprocessError) as exc:
                raise ColabError(f'could not query sessions; inspect state --config {state}') from exc
        else:
            clean = ensure_session_stopped(plan.session, endpoint_id=endpoint, **check)
        if not (stop_ok and clean):
            raise ColabError(f'could not confirm Colab session {plan.session!r} stopped; '
                             f'inspect state --config {state}')
        shutil.rmtree(state.parent, ignore_errors=True)


def _execute_plan(plan, pack_parts, transfer_dir, runner):
    report = {}
    sizes = {}
    try:
        # The first step is new. Even if it raises, a VM may have been allocated.
        for step in plan.steps:
            if step.always:
                continue
            if step.stage == 'upload_album':
                for part in pack_parts:
                    cmd = [*step.cmd[:-2], str(part), f'/content/{part.name}']
                    _run_step(plan, ColabPlanStep(step.stage, cmd), runner)
                    part.unlink()
            elif plan.task in ALBUM_TASKS and step.stage == 'download_audio':
                _download_track(plan, step, sizes.get(Path(step.cmd[-1]).name), transfer_dir, runner)
            else:
                _run_step(plan, step, runner)
                if step.stage == 'download_report':
                    report = _read_report(Path(step.cmd[-1]))
                    if plan.task in ALBUM_TASKS:
                        try:
                            sizes = {r['output_name']: r['output_bytes'] for r in report['tracks'].values()}
                        except (KeyError, AttributeError, TypeError) as exc:
                            raise ColabError('invalid track table in album worker report') from exc
    finally:
        if not plan.keep_session:
            _stop_and_verify(plan, runner)
    return report


def run_colab_job(
    config: ColabJobConfig,
    *,
    runner: Any = subprocess.run,
) -> ColabJobResult:
    """Execute (or dry-run) a Colab GPU restoration job with hard VM auto-stop confirmation."""
    plan = build_colab_job_plan(config)
    if config.dry_run:
        return ColabJobResult(
            executed=False,
            dry_run=True,
            plan=plan,
            returncode=0,
        )

    out_dir = Path(plan.out_dir)
    input_path = Path(plan.input_path)
    worker_script_path = Path(plan.worker_script_path)
    session_state_path = Path(plan.session_state_path)
    outputs = [out_dir / name for _, name in plan.tracks]
    is_album = plan.output_filename is None
    album_job = plan.task in ALBUM_TASKS
    # CLI state may need to survive a failed teardown. Keep bulky transfer
    # scratch separate so it can always be discarded without losing tokens.
    transfer_dir = session_state_path.parent / 'transfer'
    pack_path = transfer_dir / PACK_NAME
    pack_parts = []
    worker_report_path = out_dir / "worker_report.json"
    manifest_path = out_dir / "manifest.json"
    out_lock_path = out_dir / ".mr_colab_run.lock"
    lock_acquired = False
    attempted = False

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Acquire task-independent atomic lock BEFORE checking existing artifacts and
        # hold it through manifest write & Drive upload so concurrent jobs cannot race.
        try:
            with out_lock_path.open("x", encoding="utf-8") as fh:
                lock_acquired = True
                fh.write(f"{plan.session}\n")
        except FileExistsError as exc:
            raise ColabError(
                f"out_dir is already locked by another active run: {out_dir} (use a fresh --out-dir per run)"
            ) from exc

        for existing in (*outputs, worker_report_path, manifest_path, worker_script_path):
            if existing.exists() or existing.is_symlink():
                raise ColabError(
                    f'refusing to overwrite existing output artifact: {existing} (use a fresh --out-dir per run)'
                )

        if is_album:
            metrics_before = None
            digests = {p.name: sha256_file(p) for p, _ in plan.tracks}
        else:
            metrics_before = measure_audio_file(input_path)
            digests = {input_path.name: metrics_before['sha256']}
        if album_job:
            transfer_dir.mkdir()
            _pack_album(pack_path, plan.tracks)
            pack_parts = split_transfer(pack_path, TRANSFER_BYTES)
        worker_source = render_worker_script(
            task=plan.task,
            tracks=[(p.name, name) for p, name in plan.tracks],
            pack_parts=[p.name for p in pack_parts],
            extra_options=config.extra_options,
        )
        with worker_script_path.open('x', encoding='utf-8') as fh:
            fh.write(worker_source)

        cu_before = cu_after = None
        if config.min_cu is not None:
            # Fail fast BEFORE `colab new`: an insufficient balance must never allocate a VM.
            cu_before = query_compute_units(
                auth=plan.auth, colab_bin=plan.post_check_cmd[0],
                session_config=session_state_path, runner=runner,
            )
            if cu_before < config.min_cu:
                raise ColabError(
                    f"insufficient compute units: balance {cu_before} < required min_cu "
                    f"{config.min_cu}; no VM allocated"
                )

        attempted = True
        colab_meta = _execute_plan(plan, pack_parts, transfer_dir, runner)
        sessions_clean = None if plan.keep_session else True
        if config.min_cu is not None:
            cu_after = query_compute_units(
                auth=plan.auth, colab_bin=plan.post_check_cmd[0],
                session_config=session_state_path, runner=runner,
            )

        for output in outputs:
            if not output.is_file():
                raise ColabError(f'Colab job finished without expected output artifact: {output}')

        rows = colab_meta.get('tracks', {})
        if album_job and (not isinstance(rows, dict) or set(rows) != set(digests)):
            raise ColabError('worker report track list does not match album')
        for (source, name), output in zip(plan.tracks, outputs):
            meta = colab_meta
            if album_job:
                row = rows[source.name]
                if row.get('output_name') != name:
                    raise ColabError('worker report output name mismatch')
                meta = {**colab_meta, 'input_sha256': row.get('input_sha256'),
                        'output_sha256': row.get('output_sha256')}
            _validate_worker_report(meta, expected_task=plan.task, input_sha256=digests[source.name],
                                    output_sha256=sha256_file(output))
            with output.open('rb') as fh:
                if fh.read(4) != b'fLaC' or F.ffprobe_audio(str(output))['bps'] != 24:
                    raise ColabError(f'expected native 24-bit FLAC: {output}')

        metrics_after = None if is_album else measure_audio_file(outputs[0])

        drive_uri: str | None = (
            build_remote_uri(config.drive_subpath, remote_base=config.drive_remote_base)
            if config.drive_subpath
            else None
        )

        if is_album:
            manifest = dict(task=plan.task, gpu=plan.gpu, session=plan.session, drive_uri=drive_uri,
                            colab_metadata=colab_meta, sessions_clean_after=sessions_clean)
        else:
            manifest = build_manifest(
                task=plan.task, gpu=plan.gpu, session=plan.session, input_path=input_path,
                output_paths=[*outputs, worker_report_path], metrics_before=metrics_before,
                metrics_after=metrics_after, colab_metadata=colab_meta, drive_uri=drive_uri,
            )
        if config.min_cu is not None:
            manifest.update(cu_before=cu_before, cu_after=cu_after, cu_delta=cu_before - cu_after)
        if config.arena_release is not None:
            manifest['releases'] = [config.arena_release]
        write_manifest(manifest_path, manifest)

        drive_transfers: list[DriveTransferResult] = []
        if config.drive_subpath:
            # Upload ONLY the explicit artifacts of this run (never arbitrary files in out_dir).
            base_sub = config.drive_subpath.rstrip("/")
            for artifact in (*outputs, worker_report_path, manifest_path):
                drive_transfers.append(
                    upload_path(
                        artifact,
                        f"{base_sub}/{artifact.name}",
                        remote_base=config.drive_remote_base,
                        dry_run=False,
                        verify=True,
                        rclone_bin=config.rclone_bin,
                        runner=runner,
                    )
                )

        return ColabJobResult(
            executed=True,
            dry_run=False,
            plan=plan,
            returncode=0,
            output_audio_path=None if is_album else str(outputs[0]),
            manifest_path=str(manifest_path),
            manifest=manifest,
            sessions_clean_after=sessions_clean,
            drive_transfers=drive_transfers,
        )
    finally:
        shutil.rmtree(transfer_dir if attempted else session_state_path.parent, ignore_errors=True)
        if lock_acquired and out_lock_path.exists():
            out_lock_path.unlink()
