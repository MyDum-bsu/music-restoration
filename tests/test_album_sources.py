"""Offline lossless ancestry, hostile rip metadata, tags and lookup fallbacks."""
from pathlib import Path
import io
import json
import shutil
import subprocess
from types import SimpleNamespace

from mutagen.flac import FLAC, Picture
import numpy as np
from PIL import Image
import pytest
from scipy import signal
from scipy.io import wavfile

from rnext.album import sources as src, metadata as meta
from rnext.cloud.colab_worker import write_flac24

FIXTURES = Path(__file__).parent / "fixtures"


def test_eac_mixed_encoding_and_mismatch(tmp_path):
    p = tmp_path / "eac.log"
    p.write_bytes("Пик 97,2 %\nCRC теста: ABCDEF12\nCRC копии ABCDEF13\nОшибок не произошло".encode("utf-16"))
    facts = src.eac_evidence(src.text_file(p))
    assert facts["rip_errors"] and facts["clean_footer"] and facts["peaks"] == [97.2]
    facts = src.eac_evidence("Test CRC 012345AB\nCopy CRC 012345ab\nNo errors occurred")
    assert facts["matched_crcs"] == 1 and not facts["rip_errors"]
    assert src.eac_evidence("Suspicious position 0:12")["rip_errors"]


def test_tracker_reordered_markup_and_incomplete_rows():
    facts = src.tracker_evidence((FIXTURES / "topic_music_24bit.html").read_text())
    assert "Balls to the Wall" in facts["title"] and 8 <= facts["dr"] <= 20
    candidates = src.tracker_candidates((FIXTURES / "tracker_editions.html").read_text(),
                                        "Accept - Balls to the Wall")
    assert [r["topic"] for r in candidates] == ["145", "148"]


def test_mp3_to_96k_flac_rejected_real_codec(tmp_path):
    rng = np.random.default_rng(947)
    x = rng.normal(size=(3*44100, 2)).astype("f") * .12
    original = tmp_path / "music.wav"
    mp3 = tmp_path / "music.mp3"
    flac = tmp_path / "fake.flac"
    wavfile.write(original, 44100, x)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(original), "-c:a", "libmp3lame",
                    "-b:a", "128k", str(mp3)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp3), "-ar", "96000", str(flac)], check=True)
    row = src.rank_edition(src.describe_source(tmp_path, [flac]))
    assert "suspected_lossy_cutoff" in row["reasons"]
    with pytest.raises(ValueError, match="suspected_lossy_cutoff"):
        src.choose([row])
    assert not src.cutoff_evidence(x, 44100)["suspect"]
    # Silence and an inverted single partial are not transcode evidence.
    assert not src.cutoff_evidence(x*0, 44100)["suspect"]
    a = np.sin(np.arange(44100) * 2*np.pi*14000/44100.)
    assert not src.cutoff_evidence(np.column_stack([a, -a]), 44100)["suspect"]


@pytest.mark.parametrize("clock", [44100, 48000])
def test_coherent_interpolation_image_quarantined_without_a_steep_cutoff(tmp_path, clock):
    """The same high band energy from an independent signal must pass."""
    sr = 96000
    rng = np.random.default_rng(456)
    taps = signal.firwin(361, clock/2 - 1000, fs=sr)

    def band():
        return signal.lfilter(taps, [1.], rng.normal(scale=.07, size=(sr*2, 1)), axis=0)

    x = band()
    noise = rng.normal(scale=.00006, size=x.shape)
    level = .015 if clock*2 == sr else .03
    carrier = level * np.cos(2*np.pi*clock*np.arange(len(x))/sr)[:, None]
    for sibling, expected in ((x, True), (band(), False)):
        flac = tmp_path / f"{expected}.flac"
        write_flac24(flac, x + noise + sibling*carrier, sr)
        row = src.rank_edition(src.describe_source(tmp_path, [flac]))
        spectrum = row["tracks"][0]["spectrum"]
        assert spectrum["drop_db"] < 40
        assert spectrum["suspect"] is expected and row["eligible"] is not expected
        if expected:
            assert row["reasons"] == ["suspected_upsampling"]
            assert spectrum["reason"] == "resampling_image"
            assert spectrum["prior_rate_hz"] == clock and spectrum["coherent_width_hz"] >= 400


def test_natural_high_rate_controls_do_not_imply_resampling():
    sr = 96000
    rng = np.random.default_rng(3582)
    x = rng.normal(scale=.08, size=(2*sr, 2))
    t = np.arange(len(x))[:, None] / sr
    single = x * np.exp(-150 * np.abs(t-1))
    dark = signal.sosfilt(signal.butter(8, 9000, fs=sr, output="sos"), x, axis=0)
    for audio in (x, x[:sr//2], dark, single, x*1.e-4, np.sin(2*np.pi*633*t)*.5,
                  np.tile(x[:sr//10], (20, 1))):
        pcm = (np.rint(audio*8388608) / 8388608).astype("f")
        assert not src.cutoff_evidence(pcm, sr)["suspect"]


def test_only_low_partials_carry_a_resampling_image():
    sr = 96000
    rng = np.random.default_rng(4821)
    x = rng.normal(scale=.06, size=(2*sr, 1))
    carrier = .015 * (-1.)**np.arange(len(x))[:, None]
    audio = signal.sosfilt(signal.butter(5, 9000, fs=sr, output="sos"), x, axis=0)
    # A zero-phase low-pass isolates the mirrored band without delay across windows.
    filt = signal.butter(12, 790, fs=sr, output="sos")
    floor = rng.normal(scale=.00003, size=x.shape)
    for signal_source, expected in ((x, True), (rng.normal(scale=.06, size=x.shape), False)):
        low = signal.sosfiltfilt(filt, signal_source, axis=0)
        y = (audio + carrier*low + floor).astype("f")
        assert src._resampling_image(y, sr, edge_bins=80) is None
        assert src.cutoff_evidence(y, sr)["suspect"] is expected


def test_dynamics_outweigh_remaster_label_and_rip_errors(tmp_path):
    clean = tmp_path / "first pressing"
    loud = tmp_path / "remaster"
    rng = np.random.default_rng(77)
    x = rng.normal(size=(24000, 2))*.1
    for d, pcm in ((clean, x), (loud, np.clip(x*8, -.5, .5))):
        d.mkdir()
        write_flac24(d / "01.flac", pcm, 12000)
    rows = [src.rank_edition(src.describe_source(r, ps)) for r, ps in src.editions(tmp_path)]
    assert rows[src.choose(rows)]["edition"] == clean.name
    (clean / "rip.log").write_text("There were errors")
    assert not src.rank_edition(src.describe_source(clean, [clean / "01.flac"]))["eligible"]


def image_bytes(size):
    stream = io.BytesIO()
    Image.new("RGB", (size, size), "#ee7733").save(stream, format="PNG")
    return stream.getvalue()


class Result:
    def __init__(self, raw, code=200):
        self.raw = raw if isinstance(raw, bytes) else json.dumps(raw).encode()
        self.status_code = code

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def iter_content(self, size):
        yield self.raw


def test_mb_discogs_lrclib_fallback_embeds_real_verified_art_and_lrc(tmp_path, monkeypatch):
    srcfile = tmp_path / "01.flac"
    target = tmp_path / "tagged.flac"
    write_flac24(srcfile, np.zeros((16000, 2)), 8000)
    shutil.copyfile(srcfile, target)
    (tmp_path / "cover.jpg").write_bytes(b"bad")
    (tmp_path / "front.png").write_bytes(image_bytes(250))
    srcfile.with_suffix(".lrc").write_text("[55:55.99]wrong recording")
    monkeypatch.setenv("DISCOGS_TOKEN", "local")
    def get(url, **kw):
        if url == meta.MB:
            return Result(b"broken response")
        if url.endswith("database/search"):
            return Result({"results": [{"id": 12, "title": "Band - Music"}]})
        if url.endswith("/releases/12"):
            return Result({"year": 1990, "tracklist": [{"title": "Intro"}],
                           "images": [{"type": "primary", "uri": "https://i.discogs.com/cover"}]})
        if url.endswith("/cover"):
            return Result(image_bytes(1250))
        track = dict(artistName="Band", trackName="Intro", duration=2., syncedLyrics="[00:01.000]some words")
        if url == meta.LRCLIB + "get":
            return Result(dict(track, duration=44))
        assert url == meta.LRCLIB + "search"
        return Result([dict(track, artistName="Other Band"), track])
    cat = meta.Catalog(False, get=get)
    data = cat.album(tmp_path, [srcfile], "Band", "Music", tmp_path)
    assert data["metadata_source"] == "Discogs" and data["cover"]["width"] == 1250
    release = SimpleNamespace(data=data, path=tmp_path)
    result = meta.tag(srcfile, target, release, 1, 1, 2., cat)
    tags = FLAC(target)
    assert tags["title"] == ["Intro"] and tags["discogs_release_id"] == ["12"]
    assert result["synced"] and result["lyrics_source"] == "LRCLIB"
    assert tags["syncedlyrics"][0] == target.with_suffix(".lrc").read_text().strip()
    assert tags.pictures[0].width == 1250 and tags.pictures[0].height == 1250


def test_cover_archive_and_genius_fallback_never_marked_synced(tmp_path, monkeypatch):
    monkeypatch.setenv("GENIUS_ACCESS_TOKEN", "local")
    monkeypatch.setattr(meta.time, "sleep", lambda t: None)
    album_id = "abcd1234-1234-4321-9210-abcd12345678"
    def get(url, **kw):
        if url == meta.MB:
            row = {"id": album_id, "title": "Music", "artist-credit": [{"name": "Band"}]}
            return Result({"releases": [None, row]})
        if url == meta.MB + album_id:
            return Result({"media": [{"tracks": [{"title": "Intro"}]}]})
        if url.endswith("/front-1200"):
            return Result(image_bytes(1200))
        if url == meta.GENIUS:
            return Result({"response": {"hits": [{"result": {"primary_artist": {"name": "Band"},
                "title": "Intro", "url": "https://genius.com/demo"}}]}})
        if url == "https://genius.com/demo":
            return Result((FIXTURES / "genius_lyrics.html").read_bytes())
        return Result({}, 404)
    catalog = meta.Catalog(False, get=get)
    path = tmp_path / "01.wav"
    wavfile.write(path, 8000, np.zeros(8000, dtype="i2"))
    data = catalog.album(tmp_path, [path], "Band", "Music", tmp_path)
    assert data["mbid"] == album_id and data["cover"]["source"] == "Cover Art Archive"
    origin, synced, plain = catalog.lyrics(path, dict(artist="Band", title="Intro", album="Music"), 2)
    assert origin == "Genius" and synced is None
    assert plain == "A test line\nSome words end\nSecond section"


@pytest.mark.parametrize("bad", ["no timing", "[ar:artist]", "[10:00.00]wrong track",
                                  "[00:05]later\n[00:01]earlier", "[00:65]bad",
                                  "[offset:30000]\n[00:00.5]bad", "[00:03][00:02]bad",
                                  "[00:01]text[00:02]bad", "[offset:oops]\n[00:02]bad"])
def test_bad_timestamps(bad):
    assert meta.synced(bad, 10.) is None


def test_tracker_download_rejected_edition_then_resume_without_reacquisition(tmp_path, monkeypatch):
    from dataclasses import asdict
    from rnext.album.pipeline import Request, _locate
    from rnext.album.store import State

    query = "Accept - Balls to the Wall"
    calls = []
    class Client:
        def search(self, title):
            assert title == query
            return SimpleNamespace(text=(FIXTURES / "tracker_editions.html").read_text())

        def view_topic(self, number):
            return SimpleNamespace(text=(FIXTURES / "topic_music_24bit.html").read_text())

        def download_torrent(self, url, dest):
            assert url.startswith(src.FORUM + "dl.php?t=")
            Path(dest).write_text(url.split("=")[-1])

    def download(source, target):
        tid = Path(source).read_text()
        calls.append(tid)
        target.mkdir()
        if tid == "145":
            (target / "01.flac").write_bytes(b"malformed stream")
        else:
            wavfile.write(target / "01.wav", 8000, np.zeros(8000, dtype="i2"))

    monkeypatch.setattr(src, "RTClient", Client)
    monkeypatch.setattr(src, "download_torrent", download)
    request = Request(query, str(tmp_path / "delivery"), library=str(tmp_path / "empty"),
                      drive=False, tracker=True)
    for _ in range(2):
        with State(tmp_path / "state") as state, state.run(asdict(request)) as job:
            _, items, ranking, _ = _locate(state, job, request)
            assert len(items) == 1 and ranking["topic"] == "148"
            assert ranking["editions"][0]["reasons"][0] == "corrupt_or_unreadable"
    assert calls == ["145", "148"]


def test_inbox_lookup_and_discs(tmp_path):
    root = tmp_path / "Band" / "Dreams"
    for disc in ("CD2", "CD10", "CD1"):
        directory = root / disc
        directory.mkdir(parents=True)
        (directory / "01.flac").touch()
    assert src.local_editions("Band - Dreams", tmp_path) == [root]
    assert src.local_editions("Dreams", tmp_path) == [root]
    assert src.local_editions("Dreams", tmp_path, exclude=root) == []
    assert [t.parent.name for t in src.editions(root)[0][1]] == ["CD1", "CD2", "CD10"]
    (tmp_path / "Other Band/Dreams").mkdir(parents=True)
    with pytest.raises(ValueError, match="ambiguous"):
        src.local_editions("Dreams", tmp_path)


def test_title_only_discovery_pins_artist_even_without_embedded_tags(tmp_path):
    from dataclasses import asdict
    from rnext.album.pipeline import _locate, Request
    from rnext.album.store import State

    root = tmp_path / "inbox" / "An Artist - Lost Days"
    root.mkdir(parents=True)
    wavfile.write(root / "01.wav", 8000, np.zeros(8000, dtype="i2"))
    request = Request("Lost Days", str(tmp_path / "out"), library=str(root.parent), offline=True)
    with State(tmp_path / "state") as state, state.run(asdict(request)) as job:
        directory, _, audit, _ = _locate(state, job, request)
        assert directory == root and audit["artist_hint"] == "An Artist"


def test_no_lossless_claim_on_32_bit_or_mixed_rate_input(tmp_path):
    path = tmp_path / "native.wav"
    wavfile.write(path, 44100, np.arange(44100, dtype="i4"))
    row = src.rank_edition(src.describe_source(tmp_path, [path]))
    assert not row["eligible"] and "unsupported_source_precision" in row["reasons"]
    paths = [tmp_path / f"{sr}.wav" for sr in (8000, 12000)]
    for rate, item in zip((8000, 12000), paths):
        wavfile.write(item, rate, np.zeros(rate, dtype="i2"))
    row = src.rank_edition(src.describe_source(tmp_path, paths))
    assert not row["eligible"] and "incompatible_gapless_formats" in row["reasons"]


def test_copied_flac_drops_invalid_timed_tags_and_tiny_front_only(tmp_path):
    original, target = tmp_path / "song.flac", tmp_path / "copy.flac"
    write_flac24(original, np.zeros((8000, 1)), 8000)
    audio = FLAC(original)
    for kind in (3, 4):
        picture = Picture()
        picture.type, picture.mime, picture.data = kind, "image/png", image_bytes(80)
        audio.add_picture(picture)
    audio["synced_lyrics"] = audio["lyrics"] = ["[22:00]wrong duration"]
    audio.save()
    catalog = meta.Catalog(True)
    release = SimpleNamespace(path=tmp_path, data=catalog.album(tmp_path, [original], "A", "B", tmp_path))
    assert release.data["cover"] is None
    shutil.copyfile(original, target)
    info = meta.tag(original, target, release, 1, 1, 1., catalog)
    assert not info["synced"] and info["lyrics_source"] == "unavailable"
    tagged = FLAC(target)
    assert [p.type for p in tagged.pictures] == [4]
    assert not any(name in tagged for name in (*meta.SYNCED_FIELDS, "lyrics"))
    assert [p.type for p in FLAC(original).pictures] == [3, 4]
    original.with_suffix(".LRC").write_text("[offset:20]\n[00:00.50]correct")
    info = meta.tag(original, target, release, 1, 1, 1., catalog)
    assert info["synced"] and info["lyrics_source"] == "sidecar"


def test_tracker_partial_resume_rechecks_pieces_and_requires_same_descriptor(tmp_path, monkeypatch):
    from rnext.cloud import torrent_intake
    from rnext.album.store import STAGES, State

    body, calls = [b"private descriptor"], []

    class Client:
        def download_torrent(self, url, dest):
            Path(dest).write_bytes(body[0])

    def fake_run(cmd, **kw):
        calls.append(cmd)
        dest = Path(cmd[cmd.index("--dir") + 1])
        if len(calls) == 1:
            (dest / "one.flac").write_bytes(b"piece")
            raise InterruptedError
        assert (dest / "one.flac").read_bytes() == b"piece"
        assert "--check-integrity=true" in cmd and "--bt-hash-check-seed=false" in cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(src, "RTClient", Client)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/aria2c")
    monkeypatch.setattr(src, "download_torrent",
                        lambda path, dest, **kw: torrent_intake.download_torrent(path, dest, runner=fake_run, **kw))
    with State(tmp_path / "state") as state, state.run({"name": "subject"}) as job:
        def step():
            return state.step(job, STAGES[0], "topic-123", "123", lambda target:
                              src.fetch_topic("123", target), resume_transfer=True)
        with pytest.raises(InterruptedError):
            step()
        body[0] = b"changed"
        with pytest.raises(ValueError, match="descriptor changed"):
            step()
        body[0] = b"private descriptor"
        first = step()
        assert first.digest == step().digest and len(calls) == 2
        assert not any(name.endswith(".torrent") for name in first.files)
