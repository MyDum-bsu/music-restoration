"""Lossless I/O, disc images, hostile encodings and truncated data."""
from dataclasses import asdict
import shutil
import wave

from mutagen.flac import FLAC
import numpy as np
import pytest

from rnext import cue, features
from rnext.album import pcm, pipeline, sources
from rnext.album.store import State
from rnext.cloud.colab_worker import write_flac24


@pytest.mark.parametrize("bits", [16, 24])
def test_exact_negative_full_scale_wav_and_truncation(tmp_path, bits):
    mx = 1 << (bits-1)
    words = np.array([-mx, -mx+1, -1, 0, 1, mx-1]*40, dtype="<i4")
    file = tmp_path / "stereo.wav"
    with wave.open(str(file), "wb") as out:
        out.setnchannels(2)
        out.setframerate(48000)
        out.setsampwidth(bits//8)
        data = words.view("u1").reshape(-1, 4)[:, :bits//8].tobytes()
        out.writeframes(data)
    decoded, rate = pcm.decode(file)
    assert rate == 48000
    np.testing.assert_array_equal(decoded, words.reshape(-1, 2)/mx)
    file.write_bytes(file.read_bytes()[:-6])
    with pytest.raises(ValueError, match="frame count"):
        pcm.decode(file)


def test_strict_flac_checksum_and_fallback_agree(tmp_path, monkeypatch):
    x = np.random.default_rng(52).uniform(-.87, .87, (12000, 2))
    file = tmp_path / "audio.flac"
    write_flac24(file, x, 12000)
    expected, rate = features.decode_f32(str(file), channels=None, strict=True)
    decoded, sr = pcm.decode(file)
    assert sr == rate
    np.testing.assert_array_equal(expected, decoded)
    with monkeypatch.context() as m:
        m.setattr(shutil, "which", lambda _: None)
        np.testing.assert_array_equal(pcm.decode(file)[0], decoded)
    # In FLAC STREAMINFO the 16-byte MD5 is at offset 18 after the block header.
    if shutil.which("flac"):
        altered = bytearray(file.read_bytes())
        assert altered[:4] == b"fLaC" and FLAC(file).info.md5_signature
        altered[4 + 4 + 18] ^= 1
        file.write_bytes(altered)
        with pytest.raises(ValueError, match="FLAC"):
            pcm.decode(file)


def test_multi_disc_cue_utf16_gaps_and_performer(tmp_path):
    root = tmp_path / "album"
    originals = []
    for n in (1, 2):
        disc = root / f"CD{n}"
        disc.mkdir(parents=True)
        image = np.random.default_rng(91+n).normal(0, .02, (16000, 1))
        path = disc / "image.flac"
        write_flac24(path, image, 8000)
        originals.append(path)
        (disc / "Image.CUE").write_text(
            'FILE "image.wav" WAVE\n track 01 audio\n title "Первый"\n performer "Солист"\n'
            ' INDEX 01 00:00:03\nTRACK 02 AUDIO\nTITLE "Encore"\n INDEX 00 00:00:55\n'
            ' INDEX 01 00:01:04\n', encoding="utf-16")
    request = pipeline.Request("Test - Live", str(tmp_path / "release"), offline=True)
    description = sources.describe_source(root, originals)
    with State(tmp_path / "state") as state, state.run(asdict(request)) as job:
        tracks = pipeline._expand_images(state, job, description, [{"bps": 24}, {"bps": 24}])
    assert [t["id"] for t in tracks] == ["001", "002", "003", "004"]
    for i, origin in enumerate(originals):
        a, b = tracks[2*i:2*i+2]
        assert a["cue_artist"] == "Солист" and a["cue_title"] == "Первый"
        assert b["cue_title"] == "Encore" and b["origin"] == origin
        native = [pcm.decode(t["source"])[0] for t in (a, b)]
        assert len(native[0]) == round(79/75 * 8000)
        np.testing.assert_array_equal(np.concatenate(native), pcm.decode(origin)[0])


@pytest.mark.parametrize("index", ["", "INDEX 01 00:60:00", "INDEX 01 00:01:75",
                                    "INDEX 01 00:00:00\n INDEX 01 00:01:00"])
def test_cue_timing_cannot_be_silently_repaired(index):
    with pytest.raises(ValueError, match="CUE"):
        cue.parse_cue_text("TRACK 01 AUDIO\n" + index, strict=True)
