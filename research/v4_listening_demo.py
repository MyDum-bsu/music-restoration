"""Create and check the offline listening example with the checkout's real CLI.

Run python -m research.v4_listening_demo --out out/stereo-studies from the
repository root. Only release/ is shareable. Keep the scoring key in state/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from mutagen.flac import FLAC
import numpy as np
from scipy.signal import stft

from research.bench_declipping import reconstruction_metrics
from research.corpus_synth import _clean_music_signal
from rnext.album.pcm import decode
from rnext.album.store import inventory
from rnext.cloud.colab_worker import write_flac24

RATE = 48000
NAME = "Studio Controls - Stereo Studies"
TITLES = ("Percussive attack", "Steady bias", "Clean reference")


def _cover(source, path):
    """Plot the first track's actual spectrum over 37 successive time slices."""
    samples, sr = decode(source)
    freq, _, spec = stft(samples.mean(axis=1), sr, nperseg=4096, noverlap=3072)
    paper, ink, accent = "#122234", "#fbecbe", "#69decb"
    fig = Figure(figsize=(10, 10), dpi=150, facecolor=paper)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    grid = np.geomspace(45, 16000, 170)
    x = np.linspace(.04, .96, len(grid))
    colors = LinearSegmentedColormap.from_list("bands", ["#fc7352", "#f4b588", "#6fdfcc", "#318ca8"])
    slices = np.array_split(abs(spec), 37, axis=1)
    for k in reversed(range(len(slices))):
        rms = np.interp(grid, freq, np.sqrt(np.mean(slices[k]**2, axis=1)))
        y = .08 + .014*k + .205*np.clip((20*np.log10(1e-8 + rms) + 79)/55, 0, 1)**2
        ax.fill_between(x, .05, y, color=paper, zorder=2*(40-k))
        ax.plot(x, y, lw=1.65, color=colors(k/36), zorder=2*(40-k)+1)
    for title, y in (("STEREO", .903), ("STUDIES", .803)):
        fig.text(.061, y, title, fontsize=74, fontweight="bold", color=ink,
                 fontfamily="DejaVu Sans", va="center")
    small = {"fontsize": 15, "fontfamily": "DejaVu Sans Mono", "va": "center"}
    fig.text(.956, .928, "MR  /  04", color=accent, ha="right", **small)
    fig.text(.066, .041, "S T U D I O   C O N T R O L S", color=ink, **small)
    fig.text(.949, .041, "48 kHz", color=accent, ha="right", **small)
    fig.savefig(path, dpi=150)


def _fixture(inbox):
    """Split one continuous performance. The clean targets stay in memory."""
    whole = .70 * _clean_music_signal(74141, RATE, 54, quiet_tail=True, percussive=True)
    attack, bias, clean = np.split(whole, 3)
    dc = np.full(len(bias), .031)
    ramp = .031 * np.sin(np.linspace(0, np.pi/2, 1200))**2
    dc[:1200], dc[-1200:] = ramp, ramp[::-1]
    inputs = (attack.clip(-.195, .195), bias + dc[:, None], clean)
    with TemporaryDirectory(dir=inbox.parent) as tmp:
        staged = Path(tmp) / "inbox"
        src = staged / NAME
        src.mkdir(parents=True)
        for i, (title, pcm) in enumerate(zip(TITLES, inputs, strict=True), 1):
            file = src / f"{i:02d} - {title}.flac"
            write_flac24(file, pcm, RATE)
            file.with_suffix(".lrc").write_text(
                f"[00:00.00]{title}\n[00:08.00]Second phrase\n[00:15.00]Coda\n", encoding="utf-8")
            if i == 1:
                _cover(file, src / "cover.png")
        if inbox.exists() or inbox.is_symlink():
            if inventory(inbox) != inventory(staged):
                raise FileExistsError("demo inbox differs, use a fresh output directory")
        else:
            staged.rename(inbox)
    return attack, bias, clean


def validate(out):
    """Return the blind report link and measured gains after verifying a full replay."""
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inbox, release = out / "inbox", out / "release"
    targets = _fixture(inbox)
    source_hashes = inventory(inbox)
    cli = Path(__file__).resolve().parents[1] / "mr"
    options = ["--work-dir", out / "state", "--json"]
    result = json.loads(subprocess.check_output([
        cli, "add-album", NAME, "--library", inbox, "--out", release,
        "--offline", "--require-metadata", *options]))
    files = inventory(release)
    replay = json.loads(subprocess.check_output([cli, "resume", result["job"], *options]))
    if replay != result or inventory(inbox) != source_hashes or inventory(release) != files:
        raise RuntimeError("demo changed across replay")
    if (result["critic_status"] != {"offline_mock": 2, "no_candidate": 1}
            or any(result["exposure_micro"].values()) or result["new_edge_clicks"]
            or result["album_gain_db"] or result["max_tp_dbtp"] > -1):
        raise RuntimeError("demo failed album checks")
    report = json.loads((release / "report.json").read_text(encoding="utf-8"))
    gains = {}
    inputs = sorted((inbox / NAME).glob("*.flac"))
    outputs = sorted(release.glob("*.flac"))
    for title, ref, source, master, row in zip(TITLES, targets, inputs, outputs, report["tracks"], strict=True):
        x, sr = decode(source)
        y, rate = decode(master)
        tags = FLAC(master)
        if (sr != RATE or sr != rate or x.shape != ref.shape or y.shape != ref.shape
                or not tags.get("syncedlyrics") or not tags.pictures
                or (tags.pictures[0].width, tags.pictures[0].height) != (1500, 1500)):
            raise RuntimeError(f"unexpected demo format or metadata for {title}")
        if title == TITLES[-1]:
            if row["accepted"] or not np.array_equal(x, y):
                raise RuntimeError("demo modified the clean track")
        else:
            gain = (reconstruction_metrics(ref, y)["scale_aligned_sdr_db"]
                    - reconstruction_metrics(ref, x)["scale_aligned_sdr_db"])
            if not (gain > 0 and row["listening"]["abx"] and row["listening"]["seconds"] == 15):
                raise RuntimeError(f"demo repair or comparison failed for {title}")
            gains[title] = gain
    return {"blind_report": result["blind_report"], "work_dir": str(out / "state"),
            "listening": "offline_mock", "delta_sdr_db": gains, "files": len(files)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="dedicated demo directory")
    print(json.dumps(validate(parser.parse_args().out), indent=2))
