"""Post-freeze provenance must catch drift in the archive and the shipping tree."""
import json
from pathlib import Path
import shutil

from research.e4_archive import ARCHIVE, MANIFEST, audit_freeze


def test_frozen_and_live_sources_are_independently_checked(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / MANIFEST).parent.mkdir(parents=True)
    shutil.copy(root / MANIFEST, tmp_path / MANIFEST)
    shutil.copytree(root / ARCHIVE, tmp_path / ARCHIVE)
    for rel in json.loads((root / MANIFEST).read_text())["toolchain"]["implementation_sha256"]:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / rel, target)
    assert audit_freeze(tmp_path)["all_untouched"]
    for rel in ("rnext/dsp/repair.py", f"{ARCHIVE}/rnext/dsp/repair.py.txt", "rnext/dsp/contour.py"):
        (tmp_path / rel).write_bytes(b"changed")
        check = audit_freeze(tmp_path)
        assert not check["all_untouched"]
        assert [m["file"] for m in check["mismatches"]] == [rel]
        shutil.copy(root / rel, tmp_path / rel)
