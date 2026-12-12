"""Master and publish an album, resuming automatically at verified checkpoints."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys

from rnext.album import preflight


def _micro(value):
    try:
        amount = Decimal(value)
        if not amount.is_finite() or not 0 <= amount <= 10 or amount.as_tuple().exponent < -6:
            raise ValueError
        return int(amount * 1_000_000)
    except (ValueError, InvalidOperation) as exc:
        raise argparse.ArgumentTypeError("use a nonnegative amount with at most six decimal places") from exc


def _parser():
    parser = argparse.ArgumentParser(prog="mr", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="check dependencies and authorizations without spending")
    add = sub.add_parser("add-album", help="discover, restore, check, tag and publish one album")
    add.add_argument("album", help="'Artist - Album' or an existing album directory")
    add.add_argument("--source", action="append", type=Path, help="local edition or intake root, repeatable")
    add.add_argument("--library", type=Path, help="search this inbox instead of the configured workspace")
    add.add_argument("--out", type=Path, help="final local album directory, never overwritten")
    add.add_argument("--tracker", action="store_true", help="allow authenticated tracker acquisition")
    add.add_argument("--phone", nargs="?", const="", metavar="SERIAL", help="also verify and scan via ADB")
    add.add_argument("--qa-budget-usd", type=_micro, default=2_000_000, metavar="USD",
                     help="per-job native listening cap in USD, maximum and default 2")
    add.add_argument("--colab-cu", type=_micro, default=0, metavar="CU",
                     help="allow one T4 session with a 4 to 10 CU cap, default CPU only")
    add.add_argument("--extended-declip", action="store_true",
                     help="use 640 CPU iterations per damaged block instead of 400")
    add.add_argument("--allow-clean-trim", action="store_true",
                     help="authorize shared attenuation of protected tracks to meet -1 dBTP")
    add.add_argument("--require-metadata", action="store_true",
                     help="require high-resolution cover and synced lyrics for non-instrumentals")
    resume = sub.add_parser("resume", help="verify and resume a job, default most recent")
    resume.add_argument("job", nargs="?")
    status = sub.add_parser("status", help="list saved jobs and checkpoints")
    score = sub.add_parser("score-abx", help="score a downloaded blind ballot using the private album key")
    score.add_argument("ballot", type=Path, help="JSON saved by the listening report")
    for cmd in (doctor, add, resume, status, score):
        cmd.add_argument("--json", action="store_true", help="print machine-readable output")
        if cmd in (doctor, add):
            cmd.add_argument("--offline", action="store_true", help="no network or device I/O, mock listening")
            cmd.add_argument("--no-drive", action="store_true", help="skip Drive intake and delivery")
        if cmd != doctor:
            cmd.add_argument("--work-dir", type=Path, default=preflight.state_root(),
                             help="private local state directory, defaults to MR_STATE_DIR or XDG state")
    return parser


def _request(args):
    from rnext.album.delivery import component
    from rnext.album.pipeline import Request

    name = args.album.strip()
    if not name:
        raise ValueError("provide a nonempty album name or directory")
    if not args.source and not args.library and Path(name).expanduser().is_dir():
        args.source = [Path(name)]
        name = args.source[0].expanduser().absolute().name
    roots = tuple(str(p.expanduser().absolute()) for p in (args.source or []))
    library = None if roots else str((args.library or preflight.library_root("inbox")).expanduser().absolute())
    dest = (args.out or preflight.library_root("restored") / component(name)).expanduser().absolute()
    if args.colab_cu and args.colab_cu < 4_000_000:
        raise ValueError("Colab requires a cap of at least 4 CU including shutdown reserve")
    return Request(name, str(dest), sources=roots, library=library, offline=args.offline,
                   tracker=args.tracker, drive=not (args.offline or args.no_drive), phone=args.phone,
                   usd_micro=0 if args.offline else args.qa_budget_usd, cu_micro=args.colab_cu,
                   extended_declip=args.extended_declip,
                   allow_clean_trim=args.allow_clean_trim, require_metadata=args.require_metadata)


def _run(args):
    if args.command == "doctor":
        return preflight.doctor(offline=args.offline, drive=not args.no_drive)
    from rnext.album.pipeline import Request, process
    from rnext.album.store import State

    with State(args.work_dir.expanduser()) as state:
        if args.command == "status":
            return {"jobs": state.jobs()}
        if args.command == "score-abx":
            from rnext.album.abx import score
            with args.ballot.expanduser().open("rb") as handle:
                data = handle.read(1_000_001)
            if len(data) > 1_000_000:
                raise ValueError("oversized ABX ballot")
            return score(state, json.loads(data))
        request = Request(**state.config(args.job)) if args.command == "resume" else _request(args)

        def progress(stage, job):
            print(f"[{job}] {stage}", file=sys.stderr, flush=True)

        return process(state, request, progress=progress, retry_failed=args.command == "resume")


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        result = _run(args)
    except KeyboardInterrupt:
        print("Interrupted. Continue with mr resume using the same work directory.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Subprocess arguments, remote replies and transport exceptions can contain secrets.
        detail = str(exc) if type(exc) in (ValueError, FileNotFoundError, FileExistsError, RuntimeError) else ""
        error = {"error": type(exc).__name__, "detail": detail}
        if args.json:
            print(json.dumps(error))
        else:
            print(error["error"], detail, file=sys.stderr)
        return 1
    if args.command == "doctor" and not args.json:
        for item in result["checks"]:
            print(f"{item['status']:11s} {item['name']:20s} {item['detail']}")
    else:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=None if args.json else 2))
    return 0 if result.get("ready", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
