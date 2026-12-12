"""Audit the historical E4 sources separately from the shipping implementation.

The E5 execution guard must continue to check live files, never this archive.
"""
import hashlib
import json
from pathlib import Path

MANIFEST = "research/frozen/e4-freeze-manifest.json"
ARCHIVE = "research/frozen/e4"
EXPECTED = "7c4847d4d572321cb93b4d126dfde009e832890d6b652700047287fb6dff0e55"


def audit_freeze(root: Path) -> dict:
    """Verify all 18 E4 pins and the four separately versioned production files."""
    doc = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    declared = doc.pop("freeze_sha256")
    canonical = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if declared != EXPECTED or hashlib.sha256(canonical.encode()).hexdigest() != EXPECTED:
        raise ValueError("invalid E4 freeze digest")
    pins = doc["toolchain"]["implementation_sha256"]
    archive = root / ARCHIVE
    changed = json.loads((archive / "production.json").read_text(encoding="utf-8"))
    if len(changed) != 4 or not changed.keys() <= pins.keys():
        raise ValueError("unexpected E4 production changes")
    mismatches = []

    def check(path, expected):
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        if actual != expected:
            mismatches.append({"file": str(path.relative_to(root)), "expected": expected,
                               "actual": actual})

    for rel, expected in pins.items():
        check(archive / (rel + ".txt") if rel in changed else root / rel, expected)
    count = len(pins) - len(mismatches)
    for rel, expected in changed.items():
        check(root / rel, expected)
    return {"freeze_manifest": MANIFEST, "total_pinned_files": len(pins),
            "matched_files": count, "total_pinned": len(pins), "untouched_count": count,
            "all_untouched": count == 18 and not mismatches, "mismatches": mismatches,
            "production_revisions_since_freeze": sorted(changed)}
