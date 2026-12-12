"""Offline scoring for one complete blind ballot against a private album key."""
from __future__ import annotations

import json
import re

from rnext.album.store import STAGES, State
from rnext.cloud.metrics import sha256_file


def _key(state, job):
    """Use only the committed private key. Never trust a path supplied by a ballot."""
    row = state.db.execute(
        """SELECT s.signature, s.receipt FROM steps s JOIN jobs j ON j.id=s.job
           WHERE s.job=? AND s.stage=? AND s.unit='bundle'
           AND s.status='done' AND j.status='done'""", (job, STAGES[-1])).fetchone()
    if row is None:
        raise ValueError("no completed album for this ballot in the selected work directory")
    signature, raw = row
    receipt = json.loads(raw)
    if not re.fullmatch(r"[0-9a-f]{64}", signature) or receipt["signature"] != signature:
        raise ValueError("invalid bundle signature")
    path = state.root / job / STAGES[-1] / signature / "artifacts/abx-key.json"
    files = receipt["files"]
    if path.is_symlink() or not path.is_file() or sha256_file(path) != files["abx-key.json"]:
        raise ValueError("missing or damaged private ABX key")
    key = json.loads(path.read_text(encoding="utf-8"))
    if not key or len(key) != receipt["data"]["abx_trials"]:
        raise ValueError("no valid blind trials for this album")
    return key, files


def score(state: State, ballot):
    """Separate forced-choice identification from preference. Do not change job state."""
    if (not isinstance(ballot, dict) or ballot.get("schema") != "mr-abx/v1"
            or not isinstance(ballot.get("job"), str) or not re.fullmatch(r"[0-9a-f]{24}", ballot["job"])
            or not isinstance(ballot.get("trials"), list)):
        raise ValueError("invalid ABX ballot")
    job = ballot["job"]
    key, files = _key(state, job)
    seen = set()
    correct = 0
    preferences = {"source": 0, "delivery": 0, "no_preference": 0}
    for row in ballot["trials"]:
        if (not isinstance(row, dict) or not isinstance(row.get("track"), str)
                or row["track"] not in key or row["track"] in seen
                or row.get("match") not in ("A", "B") or row.get("prefer") not in ("A", "B", "none")):
            raise ValueError("invalid or repeated ABX response")
        track = row["track"]
        seen.add(track)
        # X has a random ignored RIFF chunk. Its public checksum binds this
        # trial to a specific randomization without revealing the answer.
        if row.get("sample") != files[f"release/listening/{track}/X.wav"]:
            raise ValueError("ballot belongs to a different edition of the listening test")
        correct += row["match"] == key[track]["X"]
        if row["prefer"] == "none":
            preferences["no_preference"] += 1
        else:
            preferences["source" if row["prefer"] == key[track]["source"] else "delivery"] += 1
    if seen != set(key):
        raise ValueError("answer every blind comparison before scoring")
    return {"job": job, "trials": len(seen), "correct": correct, "preferences": preferences}
