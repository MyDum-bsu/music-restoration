"""Verify optional masters cannot influence the rendered candidate or force an incorrect match."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rnext.album import masters
from rnext.album.store import State


def test_independent_time_alignment_skips_wrong_song_and_duplicates(tmp_path, monkeypatch):
    rate = 8000
    rng = np.random.default_rng(384)
    x = rng.normal(size=(16000, 2)).astype("f") * .06
    y = x * .8
    ref = np.pad(y, ((123, 0), (0, 0)))
    other = rng.normal(size=x.shape) * .05
    root = tmp_path / "orig"
    paths = [root / f"{i:02d}.flac" for i in range(1, 4)]
    tracks = [{"source": p, "sha256": str(i), "id": f"{i:03d}", "master": Path("output"),
               "tagged": SimpleNamespace(digest="tagged")} for i, p in enumerate(paths, 1)]
    data = {**{p: x for p in paths}, Path("output"): y}
    for alias, files in (("CD", {"01.wav": ref, "02.wav": other, "02-B.wav": x}),
                         ("Reissue", {"01.wav": other})):
        folder = tmp_path / "masters" / alias
        folder.mkdir(parents=True)
        for name, pcm in files.items():
            (folder / name).write_bytes(pcm.tobytes())
            data[folder / name] = pcm
    monkeypatch.setattr(masters.quality, "decode", lambda path: (data[path], rate))
    with State(tmp_path / "state") as state, state.run({"name": "album"}) as job:
        before = y.copy()
        sides = masters.evaluate(state, job, root, tracks)
        np.testing.assert_array_equal(before, y)
        cd, reissue = sides
        assert cd["matched"] == 1 and reissue["matched"] == 0
        first, second, third = cd["tracks"]
        assert first["lag_frames"] == 123 and first["correlation_delivery"] == pytest.approx(1.)
        assert second["status"] == "duplicate" and third["status"] == "unmatched"
        assert reissue["tracks"][0]["status"] == "alignment_uncertain"
        monkeypatch.setattr(masters, "compare", lambda *args: pytest.fail("repeat comparison"))
        assert masters.evaluate(state, job, root, tracks) == sides
