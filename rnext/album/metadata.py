"""Source-first FLAC tags, checked high-resolution artwork and timestamped lyrics."""
from __future__ import annotations

import io
import json
import os
import re
import time
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
import mutagen
from mutagen.flac import FLAC, Picture
from mutagen import MutagenError
from PIL import Image, ImageOps
import requests

from rnext.album.sources import text_file, words

MB = "https://musicbrainz.org/ws/2/release/"
DISCOGS = "https://api.discogs.com"
LRCLIB = "https://lrclib.net/api/"
GENIUS = "https://api.genius.com/search"
USER_AGENT = "MusicRestoration/4.0 (https://github.com/MyDum-bsu/music-restoration)"
MAX_IMAGE = 15_000_000
TIMESTAMP = re.compile(r"\[(\d{1,3}):([0-5]\d)(?:[.:](\d{1,3}))?\]")
SYNCED_FIELDS = ("syncedlyrics", "synced_lyrics", "synchronizedlyrics")


def synced(text, duration):
    """Return LRC only if actual lyric lines have ordered, in-range timestamps."""
    if not isinstance(text, str) or len(text) > 512000:
        return None
    lines = text.lstrip("\ufeff").splitlines()
    offsets = [line.strip() for line in lines if line.strip().casefold().startswith("[offset:")]
    offset = 0.
    if offsets:
        match = re.fullmatch(r"\[offset:\s*([+-]?\d{1,8})\]", offsets[0], re.I)
        if len(offsets) != 1 or not match:
            return None
        offset = int(match[1]) / 1000.
    times = []
    for line in lines:
        line = line.strip()
        if not line or re.fullmatch(r"\[[a-zA-Z]+:.*\]", line):
            continue
        matches = list(TIMESTAMP.finditer(line))
        if not matches or matches[0].start() != 0:
            return None
        stamps = [60 * int(m[1]) + int(m[2]) + float("0." + (m[3] or "0")) - offset for m in matches]
        if (stamps != sorted(stamps) or stamps[0] < -2. or stamps[-1] > duration + 2.
                or any(line[a.end():b.start()].strip() for a, b in zip(matches, matches[1:]))):
            return None
        if line[matches[-1].end():].strip():
            times.append(stamps[0])
    if not times or times != sorted(times):
        return None
    return text.strip().lstrip("\ufeff")


def _equal(a, b):
    return bool(a and b and isinstance(a, str) and isinstance(b, str) and words(a) == words(b))


def lyric_files(source, paths, *, origin=None, cue_title=None):
    """Match sidecars to one physical track or one numbered track in a CUE image."""
    image = origin is not None and source != origin
    directory = (origin if image else source).parent
    found = []
    for path in paths:
        if path.parent != directory or path.suffix.casefold() != ".lrc":
            continue
        if image:
            # Track numbers restart per disc. Never give an image-wide LRC
            # to every split track, or borrow another song with the same index.
            match = re.fullmatch(r"(\d{1,3})[ ._-]+(.+)", path.stem)
            if not match or int(match[1]) != int(source.stem) or not _equal(match[2], cue_title):
                continue
        elif source.stem != path.stem:
            continue
        found.append(path)
    return sorted(found)


def _records(seq):
    return [s for s in seq if isinstance(s, dict)] if isinstance(seq, list) else []


def _date(value):
    if type(value) in (str, int) and re.fullmatch(r"[12]\d{3}(?:-\d\d(?:-\d\d)?)?", str(value)):
        return str(value)


def _local_tags(path):
    try:
        source = mutagen.File(path, easy=True)
        if not source or not source.tags:
            return {}
        tags = {}
        for k, value in source.tags.items():
            if isinstance(value, list) and value and isinstance(value[0], str):
                tags[str(k).lower()] = str(value[0]).strip()
        return tags
    except (OSError, MutagenError, ValueError):
        return {}


def _checked_art(raw):
    """Keep genuine artwork only, with no interpolation to manufacture resolution."""
    if not raw or len(raw) > MAX_IMAGE:
        return None
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if min(im.size) < 1000 or im.width * im.height > 45000000:
                return None
            im.load()
            if im.format in ("JPEG", "PNG") and im.getexif().get(274, 1) == 1:
                return raw, Image.MIME[im.format], im.width, im.height
            image = ImageOps.exif_transpose(im).convert("RGB")
            output = io.BytesIO()
            image.save(output, "JPEG", quality=96)
            data = output.getvalue()
            if len(data) <= MAX_IMAGE:
                return data, "image/jpeg", image.width, image.height
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def _embedded_fronts(path):
    """Read FLAC picture blocks, MP4 covers and WAVE/AIFF front-cover frames."""
    try:
        audio = mutagen.File(path)
        if audio is None:
            return
        if isinstance(audio, FLAC):
            yield from (p.data for p in audio.pictures if p.type == 3)
        elif audio.tags is not None and hasattr(audio.tags, "getall"):
            yield from (p.data for p in audio.tags.getall("APIC") if p.type == 3)
        elif path.suffix.casefold() in (".m4a", ".alac") and audio.tags:
            yield from (bytes(p) for p in audio.tags.get("covr", ()))
    except (OSError, ValueError, MutagenError):
        return


def _local_art(root, paths):
    folders = {root, *(p.parent for p in paths), root / "Scans", root / "Artwork"}
    images = [p for d in folders if d.is_dir() and not d.is_symlink() for p in d.iterdir()
              if p.is_file() and not p.is_symlink() and p.suffix.casefold() in (".jpg", ".jpeg", ".png", ".webp")
              and p.stat().st_size <= MAX_IMAGE]
    for p in sorted(images, key=lambda p: (p.stem.lower() not in ("cover", "front", "folder"),
                                          -p.stat().st_size, str(p))):
        if re.search(r"back|tray|disc|booklet", p.stem, re.I):
            continue
        picture = _checked_art(p.read_bytes())
        if picture:
            return picture, "sidecar"
    for path in dict.fromkeys(paths):
        for data in _embedded_fronts(path):
            picture = _checked_art(data)
            if picture:
                return picture, "embedded"
    return None, None


class Catalog:
    """Optional bounded HTTP reads. No provider failure is classified as a match."""
    def __init__(self, offline, *, get=requests.get):
        self.offline = offline
        self.get = get
        self.last_mb = 0.
        self.failures = []

    def fetch(self, url, *, params=None, kind="json"):
        if self.offline:
            return None
        host = urlsplit(url).hostname
        headers = {"User-Agent": USER_AGENT}
        if host == "musicbrainz.org":
            delay = self.last_mb + 1.05 - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self.last_mb = time.monotonic()
        if host == "api.discogs.com":
            token = os.environ.get("DISCOGS_TOKEN")
            if not token:
                return None
            headers["Authorization"] = "Discogs token=" + token
        if host == "api.genius.com":
            token = os.environ.get("GENIUS_ACCESS_TOKEN")
            if not token:
                return None
            headers["Authorization"] = "Bearer " + token
        limit = MAX_IMAGE if kind == "image" else 3000000
        try:
            with self.get(url, params=params, headers=headers, timeout=(5, 12), stream=True) as response:
                if response.status_code != 200:
                    self.failures.append(f"{host} HTTP {response.status_code}")
                    return None
                raw = bytearray()
                for block in response.iter_content(65536):
                    raw.extend(block)
                    if len(raw) > limit:
                        self.failures.append(f"{host} oversized response")
                        return None
                if kind == "image":
                    return bytes(raw)
                if kind == "text":
                    return raw.decode("utf-8")
                return json.loads(raw)
        except (requests.RequestException, ValueError, OSError):
            self.failures.append(f"{host} request or parse failed")
            return None

    def album(self, root, paths, artist, album, dest):
        """Resolve album identity by exact title/artist and compatible track count."""
        picture, origin = _local_art(root, paths)
        first = _local_tags(paths[0])
        artist = artist or first.get("albumartist") or first.get("artist", "")
        album = album or first.get("album") or root.name
        result = {"artist": artist, "album": album, "titles": [], "year": first.get("date"),
                  "metadata_source": "local", "cover": None}
        if not self.offline and artist:
            query = f'artist:"{artist}" AND release:"{album}"'
            data = self.fetch(MB, params={"query": query, "fmt": "json", "limit": 8})
            for row in _records(data.get("releases") if isinstance(data, dict) else None):
                credits = _records(row.get("artist-credit"))
                if not (_equal(row.get("title"), album) and credits and _equal(credits[0].get("name"), artist)):
                    continue
                mbid = row.get("id")
                if (not isinstance(mbid, str) or not re.fullmatch(r"[\da-fA-F-]{36}", mbid)
                        or row.get("track-count") not in (None, len(paths))):
                    continue
                detail = self.fetch(MB + mbid, params={"fmt": "json", "inc": "recordings"})
                media = _records(detail.get("media") if isinstance(detail, dict) else None)
                titles = [t.get("title") for disc in media for t in _records(disc.get("tracks"))]
                if len(titles) != len(paths) or not all(isinstance(t, str) and t for t in titles):
                    continue
                result.update(metadata_source="MusicBrainz", mbid=mbid, titles=titles,
                              year=result["year"] or _date(row.get("date")))
                if not picture:
                    for suffix in ("front-1200", "front"):
                        picture = _checked_art(self.fetch(f"https://coverartarchive.org/release/{mbid}/{suffix}",
                                                          kind="image"))
                        if picture:
                            origin = "Cover Art Archive"
                            break
                break
            if not picture or not result["titles"]:
                data = self.fetch(DISCOGS + "/database/search", params={
                    "artist": artist, "release_title": album, "type": "release", "per_page": 8})
                for row in _records(data.get("results") if isinstance(data, dict) else None):
                    if not _equal(row.get("title"), f"{artist} - {album}") or type(row.get("id")) is not int:
                        continue
                    info = self.fetch(DISCOGS + "/releases/" + str(row["id"]))
                    if not isinstance(info, dict):
                        continue
                    titles = [r.get("title") for r in _records(info.get("tracklist"))
                              if r.get("type_", "track") == "track"]
                    if len(titles) != len(paths) or not all(isinstance(t, str) and t for t in titles):
                        continue
                    if not result["titles"]:
                        result.update(metadata_source="Discogs", titles=titles,
                                      year=result["year"] or _date(info.get("year")), discogs_id=row["id"])
                    if not picture:
                        for image in _records(info.get("images")):
                            url = image.get("uri")
                            if (image.get("type") == "primary" and isinstance(url, str)
                                    and re.match(r"^https://(?:i\.)?discogs\.com/", url)):
                                picture = _checked_art(self.fetch(url, kind="image"))
                                if picture:
                                    origin = "Discogs"
                                    break
                    break
        if picture:
            data, mime, w, h = picture
            filename = "cover.png" if mime == "image/png" else "cover.jpg"
            (dest / filename).write_bytes(data)
            result["cover"] = {"file": filename, "width": w, "height": h,
                               "source": origin, "mime": mime}
        result["failures"] = self.failures.copy()
        return result

    def lyrics(self, source, tags, duration, *, sidecars=None):
        """Prefer synced local text, then LRCLIB direct/search, then Genius plain text."""
        existing = _local_tags(source)
        if sidecars is None:
            sidecars = lyric_files(source, source.parent.iterdir())
        local = set()
        for side in sidecars:
            if side.is_symlink() or not side.is_file() or side.stat().st_size >= 512000:
                continue
            text = synced(text_file(side), duration)
            if text:
                local.add(text)
        if len(local) == 1:
            return "sidecar", local.pop(), None
        for field in (*SYNCED_FIELDS, "lyrics"):
            text = synced(existing.get(field), duration)
            if text:
                return "embedded", text, None
        artist, title = tags["artist"], tags["title"]
        plain = existing.get("lyrics") or existing.get("unsyncedlyrics")
        if plain and TIMESTAMP.search(plain):
            plain = None
        plain_from = "embedded" if plain else None
        if artist and not self.offline:
            query = {"artist_name": artist, "track_name": title}
            for api in ("get", "search"):
                params = dict(query, duration=round(duration), album_name=tags["album"]) if api == "get" else query
                reply = self.fetch(LRCLIB + api, params=params)
                for row in _records([reply] if isinstance(reply, dict) else reply):
                    seconds = row.get("duration")
                    if (not _equal(row.get("trackName"), title) or not _equal(row.get("artistName"), artist)
                            or type(seconds) not in (int, float) or not abs(seconds - duration) <= 2.):
                        continue
                    text = synced(row.get("syncedLyrics"), duration)
                    if text:
                        return "LRCLIB", text, None
                    if not plain and isinstance(row.get("plainLyrics"), str):
                        plain, plain_from = row["plainLyrics"], "LRCLIB"
                    if row.get("instrumental") is True:
                        return "instrumental", None, None
            if not plain:
                reply = self.fetch(GENIUS, params={"q": artist + " " + title})
                response = reply.get("response") if isinstance(reply, dict) else None
                for hit in _records(response.get("hits") if isinstance(response, dict) else None):
                    item = hit.get("result")
                    if not isinstance(item, dict) or not isinstance(item.get("primary_artist"), dict):
                        continue
                    url = item.get("url")
                    if (not _equal(item.get("title"), title) or not _equal(item["primary_artist"].get("name"), artist)
                            or not isinstance(url, str) or not url.startswith("https://genius.com/")):
                        continue
                    html = self.fetch(url, kind="text")
                    if html:
                        plain = genius_text(html)
                        if plain:
                            plain_from = "Genius"
                            break
        return plain_from or "unavailable", None, plain


def genius_text(html):
    soup = BeautifulSoup(html, "html.parser")
    blocks = soup.select('[data-lyrics-container="true"]') or soup.select(".lyrics")
    for block in blocks:
        for br in block.find_all("br"):
            br.replace_with("\n")
    return "\n".join(b.get_text().strip() for b in blocks).strip()


def tag(source, target, release, position, count, seconds, catalog, *, cue_title=None, cue_artist=None,
        disc=None, sidecars=None):
    """Preserve source fields and embed only validated matches. Verify after saving."""
    data = release.data
    original = _local_tags(source)
    title = cue_title or original.get("title")
    if not title:
        title = (data["titles"][position-1] if data["titles"] else
                 re.sub(r"^\d{1,3}\s*[-._ ]+\s*", "", source.stem))
    tags = {"album": data["album"], "albumartist": data["artist"],
            "artist": cue_artist or original.get("artist") or data["artist"], "title": title,
            "tracknumber": str(position), "tracktotal": str(count)}
    if disc:
        tags["discnumber"] = str(disc)
    if data.get("year"):
        tags["date"] = str(data["year"])
    if data.get("mbid"):
        tags["musicbrainz_albumid"] = data["mbid"]
    if data.get("discogs_id"):
        tags["discogs_release_id"] = str(data["discogs_id"])
    before = len(catalog.failures)
    origin, lrc, plain = catalog.lyrics(source, tags, seconds, sidecars=sidecars)
    audio = FLAC(target)
    if source.suffix.lower() == ".flac":
        source_audio = FLAC(source)
        for key, values in source_audio.items():
            if key.lower().startswith(("replaygain", "r128_")):
                continue
            audio[key] = list(values)
    # Old gain tags describe another waveform and can break the album arc.
    for key in list(audio.keys()):
        if key.lower().startswith(("replaygain", "r128_")):
            del audio[key]
    for key in (*SYNCED_FIELDS, "lyrics"):
        if key in audio:
            del audio[key]
    if lrc:
        tags["syncedlyrics"] = lrc
        tags["lyrics"] = lrc
        target.with_suffix(".lrc").write_text(lrc + "\n", encoding="utf-8")
    elif plain:
        tags["lyrics"] = plain
    for key, value in tags.items():
        if value:
            audio[key] = [value]
    # A copied source may carry a thumbnail or an unreadable front picture.
    # Keep other picture types and publish only a checked front cover.
    others = [p for p in audio.pictures if p.type != 3]
    audio.clear_pictures()
    if data["cover"]:
        cover = data["cover"]
        pic = Picture()
        pic.type, pic.mime, pic.width, pic.height = 3, cover["mime"], cover["width"], cover["height"]
        pic.data = (release.path / cover["file"]).read_bytes()
        audio.add_picture(pic)
    for other in others:
        audio.add_picture(other)
    audio.save()
    check = FLAC(target)
    if any(value and check.get(key, []) != [value] for key, value in tags.items()):
        raise ValueError("FLAC tag round trip failed")
    if data["cover"] and not any(p.type == 3 and p.data == pic.data for p in check.pictures):
        raise ValueError("FLAC cover verification failed")
    return {"title": title, "lyrics_source": origin, "synced": bool(lrc),
            "failures": catalog.failures[before:]}
