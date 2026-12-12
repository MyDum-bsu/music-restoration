"""Stage, verify and publish albums independently on local disk, Drive and Android."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote

from rnext.album.store import exclusive, fingerprint, inventory, sync_dir
from rnext.cloud import drive
from rnext.cloud.metrics import sha256_file
from rnext.phone.adb import adb_bin


def component(name):
    """Make one filesystem-safe, shell-independent album or track component."""
    safe = re.sub(r"[^\w .()\-]+", "_", name).strip(" .")
    # Keep the component below 255 bytes even with UTF-8 names, a track
    # prefix and a temporary-file suffix.
    return safe[:90].encode()[:200].decode(errors="ignore").strip(" .") or "Album"


def same_tree(root, hashes):
    return root.is_dir() and not root.is_symlink() and inventory(root) == hashes


def local_copy(source, dest, hashes):
    """Commit with a same-parent rename, even when the source is on another filesystem."""
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with exclusive(dest.parent / f".{dest.name}.lock"):
        if dest.exists() or dest.is_symlink():
            if not same_tree(dest, hashes):
                raise FileExistsError(f"refusing to overwrite different release at {dest}")
        else:
            stage = dest.parent / f".{dest.name}-{fingerprint(hashes)[:16]}.part"
            if stage.is_symlink():
                raise ValueError("symlink local delivery stage")
            stage.mkdir(mode=0o700, exist_ok=True)
            for rel, digest in hashes.items():
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if any(p.is_symlink() for p in (target, *target.parents) if p.is_relative_to(stage)):
                    raise ValueError("unsafe staging path")
                if target.is_file() and sha256_file(target) == digest:
                    continue
                tmp = target.with_name("." + target.name + ".partial")
                if tmp.is_symlink():
                    raise ValueError("unsafe temporary path")
                shutil.copyfile(source / rel, tmp)
                tmp.replace(target)
            if inventory(stage, sync=True) != hashes:
                raise ValueError("local staging verification failed")
            if dest.exists():
                raise FileExistsError("destination appeared during local publish")
            stage.rename(dest)
            sync_dir(dest.parent)
            if not same_tree(dest, hashes):
                raise ValueError("published local verification failed")
    return {"path": str(dest), "verified_files": len(hashes), "digest": fingerprint(hashes)}


def _run(runner, cmd, *, timeout=120, missing=()):
    proc = runner(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    if proc.returncode in missing:
        return None
    if proc.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} {cmd[1]} failed (exit {proc.returncode})")
    return proc.stdout.strip()


def _md5(path):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


class Drive:
    """Require the configured 30 TB gdrive: account and remote MD5 support."""
    def __init__(self, base=None, *, runner=subprocess.run, binary=None):
        self.runner = runner
        self.binary = binary or drive.find_rclone_bin()
        if not self.binary:
            raise RuntimeError("rclone missing")
        self.base = (base or drive.default_remote_base()).rstrip("/")
        if not self.base.startswith("gdrive:") or self.base == "gdrive:":
            raise ValueError("use a private subfolder of gdrive:")
        drive.validate_remote_subpath(self.base.split(":", 1)[1])

    def _call(self, *args, missing=(), timeout=120):
        return _run(self.runner, [self.binary, *args, "--retries", "1", "--low-level-retries", "1"],
                    timeout=timeout, missing=missing)

    def account(self):
        raw = json.loads(self._call("about", "gdrive:", "--json", timeout=30))
        total = raw.get("total") if isinstance(raw, dict) else None
        if type(total) is not int or not 30 * 10**12 <= total <= 30 * 1024**4:
            raise ValueError("gdrive: is not the expected 30 TB account")
        return {"total_bytes": total, "free_bytes": raw.get("free")}

    def _exists(self, uri):
        text = self._call("lsjson", uri, "--stat", missing=(3, 4))
        if text is None:
            return False
        record = json.loads(text)
        if not isinstance(record, dict) or record.get("IsDir") is not True:
            raise FileExistsError("unexpected Drive path or empty stat")
        return True

    def intake(self):
        """List only candidate directories on the account checked by the pipeline."""
        uri = drive.build_remote_uri("intake", self.base)
        text = self._call("lsjson", uri, "--dirs-only", missing=(3, 4))
        if text is None:
            return []
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError("invalid intake listing")
        return [r["Name"] for r in rows if isinstance(r, dict) and r.get("IsDir") is True
                and isinstance(r.get("Name"), str)]

    def intake_manifest(self, album):
        """Pin a duplicate-free, lossless input layout before transferring any bytes."""
        from rnext.album.sources import AUDIO, AUX
        uri = drive.build_remote_uri("intake/" + drive.album_name(album), self.base)
        rows = json.loads(self._call("lsjson", uri, "--recursive", "--files-only", "--hash", timeout=300))
        if not isinstance(rows, list):
            raise ValueError("invalid Drive inventory")
        files = {}
        for row in rows:
            name = row.get("Path") if isinstance(row, dict) else None
            if not isinstance(name, str) or name in files:
                raise ValueError("missing or duplicate intake path")
            if not name.startswith(("orig/", "masters/")) or Path(name).suffix.lower() not in AUDIO | AUX:
                continue
            for part in name.split("/"):
                drive.album_name(part)
            codes = {k.lower(): v for k, v in (row.get("Hashes") or {}).items()}
            digest, size = codes.get("md5"), row.get("Size")
            if (not isinstance(digest, str) or not re.fullmatch(r"[\da-fA-F]{32}", digest)
                    or type(size) is not int or size < 0):
                raise ValueError("missing Drive intake MD5 or size")
            files[name] = [size, digest.lower()]
        if not any(p.startswith("orig/") and Path(p).suffix.lower() in AUDIO for p in files):
            raise ValueError("no intake audio under orig/")
        return files

    def pull(self, album, manifest, dest):
        """Copy missing or damaged files from the pinned snapshot without a second full transfer."""
        uri = drive.build_remote_uri("intake/" + drive.album_name(album), self.base)
        dest.mkdir(exist_ok=True)
        for extra in set(inventory(dest)) - manifest.keys():
            # Recent rclone versions can leave a named temporary file after
            # SIGKILL. Only discard recognized scratch for a pinned filename.
            name = re.sub(r"(?:\.[0-9a-f]{8})?\.partial$", "", extra)
            if name == extra or name not in manifest:
                raise ValueError("unexpected files in Drive intake staging area")
            (dest / extra).unlink()

        def matches(name):
            path = dest / name
            size, digest = manifest[name]
            return path.is_file() and path.stat().st_size == size and _md5(path) == digest

        pending = [name for name in manifest if not matches(name)]
        if pending:
            self._copy(uri, str(dest), pending)
        if set(inventory(dest)) != manifest.keys() or not all(matches(name) for name in manifest):
            raise ValueError("Drive intake contents changed or failed verification")
        return {"verified_files": len(manifest), "digest": fingerprint(manifest)}

    def _copy(self, source, dest, names):
        with TemporaryDirectory() as tmp:
            allow = Path(tmp) / "files"
            allow.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
            self._call("copy", source, dest, "--checksum", "--files-from-raw", str(allow), timeout=14400)

    def verify(self, root, uri, hashes):
        """Check the complete, duplicate-free MD5 and size inventory on Drive."""
        files = json.loads(self._call("lsjson", uri, "--recursive", "--files-only", "--hash", timeout=300))
        if not isinstance(files, list) or not files or len(files) != len(hashes):
            raise ValueError("Drive count mismatch")
        pending = set(hashes)
        for row in files:
            name = row.get("Path")
            if name not in pending:
                raise ValueError("Drive duplicate or unexpected path")
            path = root / name
            codes = {k.lower(): v for k, v in (row.get("Hashes") or {}).items()}
            if (row.get("Size") != path.stat().st_size or codes.get("md5") != _md5(path)
                    or sha256_file(path) != hashes[name]):
                raise ValueError(f"Drive hash mismatch for {name}")
            pending.remove(name)
        return True

    def existing(self, root, uri, hashes):
        """A missing release is recoverable. A changed release is a conflict."""
        return self._exists(uri) and self.verify(root, uri, hashes)

    def destination(self, album):
        return drive.build_remote_uri("Albums/" + drive.album_name(component(album)), self.base)

    def require_vacant(self, album):
        if self._exists(self.destination(album)):
            raise FileExistsError("refusing to overwrite an existing Drive release")

    def publish(self, root, album, hashes):
        info = self.account()
        label = component(album)
        uri = self.destination(album)
        if not self._exists(uri):
            size = sum((root / rel).stat().st_size for rel in hashes)
            if info["free_bytes"] is not None and info["free_bytes"] < size:
                raise ValueError("insufficient free space on Drive")
            stage = drive.build_remote_uri("Albums/.upload-" + fingerprint([label, hashes])[:24], self.base)
            # Reusing a crashed transfer only fills missing/changed files. Rclone
            # checks remote MD5 instead of relying on mtimes or matching sizes.
            # Copy only the pinned public paths even if another application
            # creates a file in the local album during the transfer.
            if not same_tree(root, hashes):
                raise ValueError("local album changed before Drive upload")
            self._copy(str(root), stage, hashes)
            self.verify(root, stage, hashes)
            if self._exists(uri):
                raise FileExistsError("Drive destination appeared during upload")
            self._call("moveto", stage, uri, "--immutable", timeout=300)
        self.verify(root, uri, hashes)
        return {**info, "uri": uri, "verified_files": len(hashes), "digest": fingerprint(hashes)}


class Phone:
    """ADB pushes go into a private staging directory on exactly one authorized device."""
    def __init__(self, serial=None, *, runner=subprocess.run, binary=None):
        self.runner = runner
        self.binary = binary or adb_bin()
        if not self.binary:
            raise RuntimeError("ADB missing")
        listed = _run(runner, [self.binary, "devices"], timeout=20)
        ready = [parts[0] for line in listed.splitlines() if len(parts := line.split()) >= 2
                 and parts[1] == "device"]
        if serial is None and len(ready) == 1:
            serial = ready[0]
        if serial not in ready:
            raise RuntimeError("select one authorized ADB device")
        self.serial = serial

    def _call(self, *args, timeout=120):
        return _run(self.runner, [self.binary, "-s", self.serial, *args], timeout=timeout)

    def _shell(self, *args):
        return self._call("shell", shlex.join(args))

    def _exists(self, path):
        answer = self._call("shell", f"if [ -e {shlex.quote(path)} ]; then echo present; else echo absent; fi")
        if answer not in ("present", "absent"):
            raise RuntimeError("ambiguous ADB path check")
        return answer == "present"

    def _matches(self, path, digest):
        result = self._shell("sha256sum", path).split()
        return bool(result and result[0].lower() == digest)

    @staticmethod
    def media(hashes):
        return {path: h for path, h in hashes.items() if "/" not in path and
                Path(path).suffix.lower() in (".flac", ".lrc", ".jpg", ".png")}

    def verify(self, dest, hashes):
        media = self.media(hashes)
        if not media or set(self._shell("ls", "-1A", dest).splitlines()) != set(media):
            raise ValueError("ADB file list mismatch")
        for rel, digest in media.items():
            if not self._matches(dest + "/" + rel, digest):
                raise ValueError(f"ADB hash mismatch for {rel}")
        return True

    def existing(self, dest, hashes):
        return self._exists(dest) and self.verify(dest, hashes)

    @staticmethod
    def destination(album):
        return "/sdcard/Music/" + component(album)

    def require_vacant(self, album):
        if self._exists(self.destination(album)):
            raise FileExistsError("refusing to overwrite an existing phone release")

    def publish(self, root, album, hashes):
        dest = self.destination(album)
        media = self.media(hashes)
        if not self._exists(dest):
            stage = "/sdcard/Music/.upload-" + fingerprint([album, media])[:24]
            self._shell("mkdir", "-p", stage)
            for rel, digest in media.items():
                path = stage + "/" + rel
                if not (self._exists(path) and self._matches(path, digest)):
                    if (root / rel).is_symlink() or sha256_file(root / rel) != digest:
                        raise ValueError("local media changed before ADB upload")
                    self._call("push", str(root / rel), path, timeout=1800)
            self.verify(stage, hashes)
            if self._exists(dest):
                raise FileExistsError("phone destination appeared during upload")
            self._shell("mv", "-T", stage, dest)
        self.verify(dest, hashes)
        return {"directory": dest, "verified_files": len(media), "digest": fingerprint(media)}

    def rescan(self, path):
        """Require a completed MediaStore request, and fail on permission errors."""
        command = shlex.join(["content", "call", "--uri", "content://media", "--method",
                              "scan_file", "--arg", path])
        try:
            reply = self._call("shell", command, timeout=30)
        except RuntimeError:
            reply = ""
        if "Bundle" in reply and not re.search("error|exception|null", reply, re.I):
            return {"path": path, "method": "scan_file"}
        uri = "file://" + quote(path, safe="/")
        reply = self._shell("am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE",
                            "-d", uri)
        if "Broadcast completed" not in reply or re.search("denied|exception|error", reply, re.I):
            raise RuntimeError("MediaStore scan not acknowledged")
        return {"path": path, "method": "broadcast"}
