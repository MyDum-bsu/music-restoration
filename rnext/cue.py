"""CUE parser for boundaries in integer samples (75 fps)."""
import re


def parse_cue(path: str, file_key: str | None = None) -> list[dict]:
    """List of cue tracks: {n, title, start_s (in 75fps seconds), performer}.

    INDEX 01 mm:ss:ff — track start; ff — CD frames (1/75 s).
    When file_key is given, other FILE blocks are ignored: only tracks of the
    same file are taken. file_key is the basename of the image-format file.
    """
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return parse_cue_text(f.read(), file_key)


def parse_cue_text(text: str, file_key: str | None = None, *, strict=False) -> list[dict]:
    """Parse an already-decoded cue. Strict mode requires every INDEX 01."""
    out = []
    cur_file = None
    for line in text.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        key, value = parts[0].upper(), parts[1].strip()
        if key == "FILE":
            cur_file = value.rsplit(None, 1)[0].strip('"')
            continue
        if file_key and cur_file and cur_file != file_key:
            continue
        if key == "TRACK":
            num = value.split()[0]
            if not num.isdecimal():
                if strict:
                    raise ValueError("invalid CUE track number")
                continue
            out.append({"n": int(num), "title": "", "start_frames": None, "performer": ""})
        elif key == "INDEX" and out and value.split()[0] == "01":
            match = re.fullmatch(r"01\s+(\d+):(\d{2}):(\d{2})", value)
            if not match or int(match[2]) >= 60 or int(match[3]) >= 75:
                raise ValueError("invalid CUE time")
            if strict and out[-1]["start_frames"] is not None:
                raise ValueError("duplicate CUE start")
            out[-1]["start_frames"] = (int(match[1])*60 + int(match[2]))*75 + int(match[3])
        elif key in ("TITLE", "PERFORMER") and out:
            out[-1][key.lower()] = value.strip('"')
    for track in out:
        if track["start_frames"] is None:
            if strict:
                raise ValueError("CUE track has no INDEX 01")
            track["start_frames"] = 0
    return out


def track_bounds(cue_tracks: list[dict], total_samples: int, sr: int = 44100) -> list[tuple[int, int]]:
    """Slices [start, end) in samples (end = start of the next track, up to end of file)."""
    starts = [int(round(t["start_frames"] / 75.0 * sr)) for t in cue_tracks]
    ends = starts[1:] + [total_samples]
    return list(zip(starts, ends))
