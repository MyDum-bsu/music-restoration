"""Discover authorized album sources and rank editions using measured audio evidence."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import parse_qs, urlsplit

from bs4 import BeautifulSoup
import numpy as np
from scipy import fft, signal

from rnext import features as F, planner, workspace
from rnext.album.pcm import decode
from rnext.cloud import drive
from rnext.cloud.metrics import sha256_file
from rnext.cloud.torrent_intake import download_torrent
from rnext.dsp.album_profiler import dynamics_metrics
from rnext.dsp.mastering import detect_supported_clip
from rnext.rtclient import FORUM, RTClient
from rnext.rttopic import parse_dr_table, parse_topic_page

AUDIO = {".flac", ".wav", ".aiff", ".aif", ".ape", ".wv", ".alac", ".m4a"}
AUX = {".jpg", ".jpeg", ".png", ".webp", ".cue", ".lrc", ".txt", ".log", ".html"}


def words(value):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold())


def natural(path):
    return [int(p) if i % 2 else p.casefold() for i, p in enumerate(re.split(r"(\d+)", str(path)))]


def identity(name):
    """Parse a conventional artist / album label without splitting hyphenated names."""
    fields = re.split(r"\s+[-–—]\s+", name, maxsplit=1)
    return tuple(fields) if len(fields) == 2 else ("", name)


def matches(name, query):
    """Allow an unqualified title to match an artist-qualified folder."""
    artist, album = identity(query)
    return words(name) == words(query) or (not artist and words(identity(name)[1]) == words(album))


def local_editions(query: str, library: Path | None = None, *, exclude: Path | None = None) -> list[Path]:
    """Look only in album inboxes, with one optional artist-directory level."""
    if library is None:
        try:
            library = workspace.dir_of("inbox")
        except workspace.WorkspaceError:
            library = Path.home() / "Music"
    if not library.is_dir():
        return []
    artist, album = identity(query)
    choices = []
    for directory in library.iterdir():
        if directory.is_symlink() or not directory.is_dir() or directory.name.startswith("."):
            continue
        if matches(directory.name, query):
            choices.append(directory)
        elif not artist or words(directory.name) == words(artist):
            for child in directory.iterdir():
                if child.is_dir() and not child.is_symlink() and words(child.name) == words(album):
                    choices.append(child)
    if exclude is not None:
        choices = [p for p in choices if not p.resolve().is_relative_to(exclude.resolve())]
    artists = {tuple(words(identity(p.name)[0] if p.parent == library else p.parent.name)) for p in choices}
    if not artist and len(artists) > 1:
        raise ValueError("album title is ambiguous across artists, use 'Artist - Album'")
    return sorted(choices, key=natural)


def text_file(path: Path) -> str:
    """Decode common EAC, CUE and LRC encodings including Unicode Windows exports."""
    content = path.read_bytes()
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        return content.decode("utf-16")
    if b"\0" in content[:128]:
        return content.decode("utf-16-le", errors="replace")
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("cp1251", errors="replace")


def eac_evidence(text):
    """Extract rip evidence. A clean footer alone is not a verified checksum."""
    body = " ".join(text.replace("\u00a0", " ").casefold().split())
    accurate = len(re.findall(r"accurately ripped|точно извлечен[оа]?|извлечено точно", body))
    failed = bool(re.search(r"there were errors|copy aborted|timing problem|suspicious position|"
                            r"ошибки при|были ошибки|подозрительная позиция|sync error", body))
    clean = bool(re.search(r"no errors occurred|ошибок не произошло|ошибок не обнаружено", body))
    peaks = [float(p.replace(",", ".")) for p in re.findall(
        r"(?:peak level|пик(?:овый уровень)?)\s*:?\s*(\d{1,3}(?:[.,]\d+)?)\s*%", body)]
    test = re.findall(r"(?:test crc|crc теста)\s*[:=]?\s*([\da-f]{8})\b", body)
    copy = re.findall(r"(?:copy crc|crc копии)\s*[:=]?\s*([\da-f]{8})\b", body)
    mismatch = bool(test and copy and test != copy)
    return {"accurate_mentions": accurate, "peaks": [p for p in peaks if 0 <= p <= 100],
            "matched_crcs": len(test) if test and test == copy else 0,
            "clean_footer": clean, "rip_errors": failed or mismatch}


def tracker_evidence(html):
    """Accept plain preformatted inserts and markup-heavy topic spoilers."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".post_body, .post-body, article") or soup
    text = body.get_text("\n", strip=True)
    topic = parse_topic_page(html)
    table = parse_dr_table(text)
    dr = table["official_dr"] if table else None
    if table and dr is None and table["tracks"]:
        dr = float(np.median([r["dr"] for r in table["tracks"]]))
    return {"title": topic["title"], "dr": dr, "eac": eac_evidence(text)}


def tracker_candidates(html, query):
    """Resolve numeric IDs from search links, never follow an arbitrary host in HTML."""
    artist, album = identity(query)
    if not artist:
        raise ValueError("tracker search needs an artist and album")
    rows = {}
    for link in BeautifulSoup(html, "html.parser").select("a[href*=viewtopic]"):
        try:
            url = urlsplit(link["href"])
        except ValueError:
            continue
        tid = parse_qs(url.query).get("t", [""])[0]
        title = " ".join(link.stripped_strings)
        if (not re.fullmatch(r"[0-9]{1,12}", tid) or not set(words(query)) <= set(words(title))
                or planner.GRAPH.search(title) or planner.OWN_MARK.search(title)):
            continue
        parent = link.find_parent("tr")
        seed = parent.select_one(".seedmed, .seeders, [data-seeders]") if parent else None
        value = seed.get("data-seeders", seed.get_text(strip=True)) if seed else ""
        count = int(value) if value.isdecimal() and len(value) < 10 else None
        if count == 0:
            continue
        facts = planner.score_facts({"title": title, "seeders": count,
                                     "availability": "unknown" if count is None else "live"},
                                    {"artist_tokens": planner.tokens(artist),
                                     "album_tokens": planner.tokens(album)})
        if (facts["score"] <= planner.REJECT_SCORE or facts.get("contain") != 1.
                or {"live_mismatch", "bootleg", "alt_edition", "artist_partial"} & set(facts["flags"])):
            continue
        penalty = 6 if "remaster" in title.casefold() else 0
        rows[tid] = {"topic": tid, "title": title, "seeders": count, "score": facts["score"] - penalty}
    return sorted(rows.values(), key=lambda row: (-row["score"], row["topic"]))


def acquire(query, *, drive_client=None, tracker=False):
    """Try a pre-staged private Drive album, then an explicitly enabled tracker."""
    if drive_client is not None:
        try:
            albums = [name for name in drive_client.intake() if matches(name, query)]
        except (drive.DriveError, RuntimeError, subprocess.SubprocessError):
            if not tracker:
                raise
            albums = []
        if len(albums) > 1:
            raise ValueError("ambiguous Drive intake album")
        if albums:
            return {"origin": "drive", "relative": "album", "label": albums[0],
                    "manifest": drive_client.intake_manifest(albums[0])}
    if not tracker:
        raise FileNotFoundError("album absent from inbox and Drive intake, supply --source")
    client = RTClient()
    ranked = tracker_candidates(client.search(query).text, query)
    scored = []
    for row in ranked[:5]:
        evidence = tracker_evidence(client.view_topic(row["topic"]).text)
        if evidence["eac"]["rip_errors"]:
            continue
        score = row["score"] + min(evidence["dr"] or 8, 16) + (2 if evidence["eac"]["matched_crcs"] else 0)
        scored.append({**row, "score": score, "evidence": evidence})
    if not scored:
        raise ValueError("no eligible lossless tracker match")
    return {"origin": "tracker", "ranked": sorted(scored, key=lambda row: -row["score"])}


def fetch_topic(topic, target):
    """Download only one authenticated, positively identified lossless topic."""
    if not re.fullmatch(r"[0-9]{1,12}", topic):
        raise ValueError("invalid tracker topic")
    client = RTClient()
    with TemporaryDirectory() as tmp:
        torrent = Path(tmp) / "source.torrent"
        client.download_torrent(FORUM + "dl.php?t=" + topic, str(torrent))
        # The descriptor may contain a private tracker token. Retain its hash
        # only and refuse a different descriptor on any subsequent attempt.
        digest = sha256_file(torrent)
        pin = target / "descriptor.sha256"
        album = target / "album"
        if album.exists():
            if not pin.is_file() or pin.read_text() != digest:
                raise ValueError("tracker descriptor changed during download")
            download_torrent(str(torrent), album, resume=True)
        else:
            pin.write_text(digest)
            download_torrent(str(torrent), album)
    return {"relative": "album", "topic": topic}


def _probe(path):
    """Get native stream identity and timing together before choosing a decoder."""
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                             "-show_entries", "stream=codec_name,sample_rate,channels,bits_per_raw_sample,"
                             "bits_per_sample:format=duration", "-of", "json", str(path)],
                            capture_output=True, stdin=subprocess.DEVNULL, check=True, timeout=30)
    doc = json.loads(result.stdout)
    audio = doc["streams"][0]
    return {"codec": audio["codec_name"], "sr": int(audio["sample_rate"]), "ch": int(audio["channels"]),
            "bps": int(audio.get("bits_per_raw_sample") or audio.get("bits_per_sample") or 0),
            "dur": float(doc["format"]["duration"])}


def _resampling_image(x, sr, *, edge_bins=16):
    """Look for a faint, phase-locked mirror about an earlier Nyquist frequency.

    An image left by interpolation from rate R has energy at R - f that
    follows the conjugate of the audio at f. A quiet treble roll-off alone
    has no such relationship. Two deliberately shifted controls reject
    broadband correlations from isolated attacks and periodic signals.
    """
    if sr < 88200 or sr % 25 or len(x) < sr:
        return None
    # 80 ms windows give 12.5 Hz bins. The 40 ms hop spans an integer
    # number of samples on both suspected input clocks.
    hop = sr // 25
    samples = x[:min(sr*6, 1_250_000)]
    if len(samples) < 25*hop:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(samples, 2*hop, axis=0)[::hop]
    # Keep low-level mirrors above the FFT's rounding floor.
    window = signal.windows.blackmanharris(2*hop, sym=False)
    spectrum = fft.rfft(frames * window)
    for rate in (44100, 48000):
        clock = 2*(rate // 25)
        # A 200 Hz guard at DC and the high-rate Nyquist frequency fits
        # both 100 Hz offsets and the window's 50 Hz main-lobe half-width.
        # Retain low harmonics, leaving 1.2 kHz for the transition band.
        bins = np.arange(max(edge_bins, clock - hop + edge_bins), clock//2 - 96)
        direct = spectrum[:, :, bins]
        per_frame = np.sum(abs(direct)**2, axis=1)
        energy = per_frame.sum(axis=0)
        # Effective number of active windows. A single broadband transient
        # can give a large coherence score even at unrelated frequencies.
        active = energy**2 / np.maximum(np.sum(per_frame**2, axis=0), 1e-40)

        def coherence(shift):
            mirror = spectrum[:, :, clock - bins + shift]
            power = np.sum(abs(mirror)**2, axis=(0, 1))
            # No complex conjugation here because the image is reversed.
            cross = abs(np.sum(direct * mirror, axis=(0, 1)))**2
            return cross / np.maximum(energy * power, 1e-40), power / np.maximum(energy, 1e-20)

        score, ratio = coherence(0)
        support = (score > .5) & (ratio < 1e-3) & (ratio > 1e-14) & (active >= 4)
        if support.sum() < 32:
            continue
        controls = np.maximum(coherence(-8)[0], coherence(8)[0])  # ±100 Hz
        width = float(np.count_nonzero(support & (controls < .25)) * 12.5)
        if width >= 400:
            return {"reason": "resampling_image", "prior_rate_hz": rate, "coherent_width_hz": width}
    return None


def cutoff_evidence(x, sr):
    """Flag sustained steep low-pass walls, not just a naturally dark recording.

    Pool channel powers and require a broadband shoulder before the edge.
    The result is an ancestry warning, never proof of a particular encoder.
    """
    if sr < 32000 or len(x) < 4096:
        return {"suspect": False, "reason": "insufficient_bandwidth_or_duration"}
    size = 4096 if sr <= 48000 else 8192
    bins, power = signal.welch(x, sr, nperseg=min(size, len(x)), axis=0, detrend=False)
    average = np.mean(power, axis=1)
    levels = 10 * np.log10(np.maximum(average, 1e-24))
    floor = float(np.median(levels[(bins >= 1000) & (bins < 8000)]))
    best = {"suspect": False, "drop_db": 0., "edge_hz": None}
    if floor < -135 or floor < float(levels.max()) - 78:
        return {**best, "reason": "sparse_or_quiet"}
    for edge in range(10500, min(24500, sr // 2 - 1400), 250):
        before = levels[(bins >= edge - 1800) & (bins < edge - 300)]
        after = levels[(bins >= edge + 600) & (bins < min(sr//2 - 100, edge + 4500))]
        if len(after) < 10:
            continue
        shoulder = float(np.percentile(before, 25))
        drop = shoulder - float(np.percentile(after, 90))
        if (shoulder > floor - 38 and drop > best["drop_db"]
                and float(np.percentile(levels[bins > edge + 700], 95)) < shoulder - 30):
            best = {"suspect": drop > 40 and (edge <= 19250 or sr > 48000),
                    "drop_db": round(drop, 2), "edge_hz": edge}
    if not best["suspect"]:
        image = _resampling_image(x, sr)
        if image:
            return {**best, "suspect": True, **image}
    return best


def editions(root: Path):
    """An intake root may contain orig/, alternate editions, or numbered discs."""
    if root.is_symlink():
        raise ValueError("symlink album source")
    if root.is_file() and root.suffix.lower() in AUDIO:
        return [(root.parent, [root])]
    if not root.is_dir():
        raise FileNotFoundError(root)
    base = root / "orig" if (root / "orig").is_dir() else root
    if base.is_symlink():
        raise ValueError("symlink album source")
    groups = {}
    for path in sorted(base.rglob("*"), key=natural):
        if path.is_symlink():
            raise ValueError(f"symlink in album: {path.name}")
        if (path.is_file() and path.suffix.lower() in AUDIO
                and not any(part.startswith(".") for part in path.relative_to(base).parts)
                and "masters" not in path.relative_to(base).parts):
            directory = path.parent
            if directory != base and re.fullmatch(r"(?:cd|disc|disk)[ _.-]*\d+", directory.name, re.I):
                directory = directory.parent
            groups.setdefault(directory, []).append(path)
    return list(groups.items())


def describe_source(root, paths):
    """Pin audio and metadata so a resumed job cannot silently mix editions."""
    directories = {root, root / "Scans", root / "Artwork", *(p.parent for p in paths)}
    extra = {f for directory in directories if directory.is_dir() and not directory.is_symlink()
             for f in directory.iterdir()
             if f.is_file() and f.suffix.lower() in AUX and not f.is_symlink()}
    return {"root": str(root), "tracks": [str(p) for p in paths],
            "hashes": {str(p): sha256_file(p) for p in sorted(set(paths) | extra)}}


def rank_edition(description):
    """Quarantine a broken edition without discarding a usable alternate."""
    try:
        return _measure_edition(description)
    except (subprocess.SubprocessError, IndexError, KeyError, ValueError) as exc:
        return {"edition": Path(description["root"]).name, "eligible": False,
                "reasons": ["corrupt_or_unreadable", type(exc).__name__], "tracks": []}


def _measure_edition(description):
    """Measure every track's middle excerpt and demote low-headroom reissues."""
    root = Path(description["root"])
    tracks, reasons, rip = [], [], []
    for path in description["hashes"]:
        p = Path(path)
        if p.suffix.lower() == ".log":
            rip.append(eac_evidence(text_file(p)))
        elif p.suffix.lower() == ".html":
            rip.append(tracker_evidence(text_file(p))["eac"])
    if any(r["rip_errors"] for r in rip):
        reasons.append("rip_errors")
    for name in description["tracks"]:
        path = Path(name)
        info = _probe(path)
        codec = info["codec"]
        if (codec not in ("flac", "ape", "wavpack", "alac")
                and not re.fullmatch(r"pcm_(?:[su](?:16|24|32)(?:le|be)|[su]8|f(?:32|64)(?:le|be))", codec)):
            reasons.append("lossy_codec")
            continue
        if (info["ch"] not in (1, 2) or info["sr"] < 4000 or not np.isfinite(info["dur"])
                or info["dur"] <= 0):
            reasons.append("unsupported_audio_format")
            continue
        if info["bps"] > 24 or codec.startswith("pcm_f"):
            # A float32 comparison cannot prove that low bits of wider integers
            # survived a round trip through a 24-bit delivery encoder.
            reasons.append("unsupported_source_precision")
            continue
        if info["dur"] <= 25:
            excerpt, sr = decode(path)
        else:
            excerpt, sr = F.decode_f32(name, start_s=(info["dur"]-25)/2, dur_s=25,
                                      channels=info["ch"], strict=True)
        if sr != info["sr"] or excerpt.shape[1] != info["ch"] or not np.isfinite(excerpt).all():
            reasons.append("invalid_pcm")
            continue
        spectrum = cutoff_evidence(excerpt, sr)
        mask, _ = detect_supported_clip(excerpt, sr, bits=info["bps"] or 24)
        dynamics = dynamics_metrics(excerpt, sr)
        if not np.isfinite(dynamics["dr"]):
            dynamics["dr"] = None
        if spectrum["suspect"]:
            reasons.append("suspected_upsampling" if spectrum.get("reason") == "resampling_image"
                           else "suspected_lossy_cutoff")
        tracks.append({**info, "name": path.name, "spectrum": spectrum,
                       "clip_density": float(mask.mean()), **dynamics})
    if not tracks:
        reasons.append("no_usable_audio")
    if len({(t["sr"], t["ch"]) for t in tracks}) > 1:
        reasons.append("incompatible_gapless_formats")
    values = [r["dr"] for r in tracks if r["dr"] is not None]
    dr = float(np.median(values)) if values else 0.
    if not np.isfinite(dr):
        dr = 0.
    density = float(np.mean([r["clip_density"] for r in tracks])) if tracks else 0.
    score = min(dr, 16.) - min(12., 180*density)
    score += 1.5 if any(r["matched_crcs"] for r in rip) else 0.
    score -= 3. if dr < 6.5 else 0.
    score -= 1.5 if re.search(r"remaster|loudness war", root.name, re.I) else 0.
    return {"edition": root.name, "eligible": not reasons, "reasons": sorted(set(reasons)),
            "score": score, "median_dr": dr, "rip": rip, "tracks": tracks}


def choose(rows):
    """Reject every ineligible edition, even when there is no rescue edition."""
    eligible = [i for i, row in enumerate(rows) if row["eligible"]]
    if not eligible:
        failures = ", ".join(f"{r['edition']} ({', '.join(r['reasons'])})" for r in rows)
        raise ValueError("no verified lossless edition: " + (failures or "no tracks"))
    return max(eligible, key=lambda i: (rows[i]["score"], len(rows[i]["tracks"])))
