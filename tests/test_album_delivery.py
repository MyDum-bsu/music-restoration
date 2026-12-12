"""Hostile storage and device tests. No real remote, ADB server or account."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from hashlib import md5, sha256
import io
import json
from pathlib import Path
import shlex
import subprocess
import wave

import pytest

from rnext.album import delivery, pipeline
from rnext.album.store import Artifact, State, inventory


def completed(data="", code=0):
    return subprocess.CompletedProcess([], code, data if isinstance(data, str) else json.dumps(data), "")


class Rclone:
    def __init__(self):
        self.total = 30 * 1024**4
        self.calls = Counter()
        self.files = {}
        self.corrupt = False
        self.interrupt = None

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "mock-rclone" and kwargs["timeout"] > 0
        assert cmd[-4:] == ["--retries", "1", "--low-level-retries", "1"]
        op, path = cmd[1:3]
        self.calls[op] += 1
        if op == "about":
            assert path == "gdrive:"
            return completed({"total": self.total, "free": 30 * 10**12})
        if op == "lsjson":
            if path not in self.files:
                return completed("", 3)
            if "--stat" in cmd:
                return completed({"IsDir": True})
            assert "--hash" in cmd and "--recursive" in cmd
            return completed([{"Path": p, "Hashes": {"MD5": "bad" if self.corrupt else md5(
                data, usedforsecurity=False).hexdigest()}, "Size": len(data)}
                for p, data in self.files[path].items()])
        if op == "copy":
            assert "--checksum" in cmd and "/.upload-" in cmd[3]
            allow = Path(cmd[cmd.index("--files-from-raw")+1]).read_text().splitlines()
            assert set(allow) == set(inventory(Path(path)))
            self.files[cmd[3]] = {p: (Path(path) / p).read_bytes() for p in allow}
        elif op == "moveto":
            assert "--immutable" in cmd and cmd[3] not in self.files
            self.files[cmd[3]] = self.files.pop(path)
        else:
            pytest.fail("unexpected Drive operation")
        if self.interrupt == op:
            self.interrupt = None
            raise InterruptedError
        return completed()


class Android:
    def __init__(self):
        self.roots, self.data = set(), {}
        self.pushes, self.scans = [], []
        self.devices = "demo device\nother offline"
        self.corrupt = self.interrupt = False
        self.content, self.broadcast = "Result: Bundle[{uri=content://media/12}]", "Broadcast completed: result=0"

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "mock-adb" and kwargs["timeout"] > 0
        if cmd[1] == "devices":
            return completed("List of devices attached\n" + self.devices)
        assert cmd[1:3] == ["-s", "demo"]
        if cmd[3] == "push":
            target = cmd[5]
            assert "/.upload-" in target
            self.data[target] = Path(cmd[4]).read_bytes()
            self.pushes.append(target)
            if self.interrupt:
                self.interrupt = False
                raise InterruptedError
            return completed()
        assert cmd[3] == "shell"
        args = shlex.split(cmd[4])
        if args[0] == "if":
            return completed("present" if args[3] in self.roots or args[3] in self.data else "absent")
        if args[0] == "mkdir":
            self.roots.add(args[2])
            return completed()
        if args[0] == "ls":
            return completed("\n".join(p.split("/")[-1] for p in self.data if p.startswith(args[2]+"/")))
        if args[0] == "sha256sum":
            digest = "wrong" if self.corrupt else sha256(self.data[args[1]]).hexdigest()
            return completed(digest+"  "+args[1])
        if args[0] == "mv":
            assert args[1] == "-T"
            old, new = args[2:]
            self.roots.remove(old)
            self.roots.add(new)
            self.data = {p.replace(old, new): val for p, val in self.data.items()}
            return completed()
        if args[0] == "content":
            assert args[-3:-1] == ["scan_file", "--arg"]
            self.scans.append(args[-1])
            return completed(self.content)
        if args[0] == "am":
            assert "android.intent.action.MEDIA_SCANNER_SCAN_FILE" in args and "%20" in args[-1]
            return completed(self.broadcast)
        pytest.fail("unexpected Android command")


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "pack" / "release"
    (root / "listening/001").mkdir(parents=True)
    for file in ("001 - North.flac", "002 - South.flac", "001 - North.lrc", "cover.png",
                 "SHA256SUMS", "report.html", "listening/001/X.wav"):
        (root / file).write_bytes(file.encode())
    return root, inventory(root)


def test_drive_wrong_account_corrupt_file_and_interrupted_rename(package):
    root, hashes = package
    fake = Rclone()
    client = delivery.Drive("gdrive:test", binary="mock-rclone", runner=fake)
    fake.total = 1
    with pytest.raises(ValueError, match="30 TB"):
        client.publish(root, "Edition", hashes)
    assert not fake.files
    fake.total = 30 * 10**12
    fake.corrupt = True
    with pytest.raises(ValueError, match="hash"):
        client.publish(root, "Edition", hashes)
    assert fake.calls["moveto"] == 0
    fake.corrupt = False
    fake.interrupt = "moveto"
    with pytest.raises(InterruptedError):
        client.publish(root, "Edition", hashes)
    before = fake.calls.copy()
    receipt = client.publish(root, "Edition", hashes)
    assert receipt["verified_files"] == len(hashes)
    assert fake.calls["copy"] == before["copy"] and fake.calls["moveto"] == 1
    fake.files[receipt["uri"]]["new file"] = b"extra"
    with pytest.raises(ValueError, match="count mismatch"):
        client.publish(root, "Edition", hashes)
    assert fake.calls["copy"] == before["copy"]


def test_adb_resume_only_missing_files_and_media_scan(package):
    root, hashes = package
    fake = Android()
    device = delivery.Phone(binary="mock-adb", runner=fake)
    fake.interrupt = True
    with pytest.raises(InterruptedError):
        device.publish(root, "Band - Album", hashes)
    receipt = device.publish(root, "Band - Album", hashes)
    assert receipt["verified_files"] == 4 and len(fake.pushes) == len(set(fake.pushes)) == 4
    assert all("report" not in p and "listening" not in p for p in fake.pushes)
    fake.corrupt = True
    with pytest.raises(ValueError, match="hash mismatch"):
        device.publish(root, "Band - Album", hashes)
    assert len(fake.pushes) == 4
    name = receipt["directory"] + "/001 - North.flac"
    assert device.rescan(name)["method"] == "scan_file"
    fake.content = "Error: unsupported call"
    assert device.rescan(name)["method"] == "broadcast"
    fake.broadcast = "Permission denied"
    with pytest.raises(RuntimeError, match="not acknowledged"):
        device.rescan(name)
    fake.devices = "demo unauthorized"
    with pytest.raises(RuntimeError, match="authorized"):
        delivery.Phone(binary="mock-adb", runner=fake)


def test_publish_recovers_at_device_and_does_not_repeat_rescans(tmp_path, package):
    root, hashes = package
    bundle = Artifact(root.parent, {}, inventory(root.parent))
    fake, handset = Rclone(), Android()
    drive = delivery.Drive("gdrive:private", runner=fake, binary="mock-rclone")
    phone = delivery.Phone(runner=handset, binary="mock-adb")
    request = pipeline.Request("A - B", str(tmp_path / "dest"), phone="demo")
    handset.interrupt = True
    def attempt():
        with State(tmp_path / "work") as state, state.run({"name": "album"}) as job:
            return pipeline._publish(state, job, request, bundle, drive, phone)
    with pytest.raises(InterruptedError):
        attempt()
    assert delivery.same_tree(Path(request.dest), hashes)
    assert not handset.scans
    result = attempt()
    assert attempt() == result
    assert fake.calls["copy"] == fake.calls["moveto"] == 1
    assert len(handset.scans) == 2 and len(handset.pushes) == 4
    assert result["local"]["digest"] == result["drive"]["digest"]
    phone.serial = "other"
    with pytest.raises(ValueError, match="ADB device changed"):
        attempt()
    phone.serial = "demo"
    handset.roots.clear()
    handset.data.clear()
    replacement = attempt()
    assert replacement["phone"]["generation"] != result["phone"]["generation"]
    assert attempt() == replacement
    assert len(handset.scans) == 4 and len(handset.pushes) == 8
    (Path(request.dest) / "report.html").write_bytes(b"edit")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        attempt()
    assert fake.calls["copy"] == 1 and len(handset.scans) == 4


@pytest.mark.parametrize("occupied", ["local", "drive", "phone"])
def test_new_job_will_not_spend_on_an_occupied_destination(tmp_path, monkeypatch, occupied):
    fake, handset = Rclone(), Android()
    remote = delivery.Drive("gdrive:private", runner=fake, binary="mock-rclone")
    phone = delivery.Phone(runner=handset, binary="mock-adb")
    dest = tmp_path / "release"
    request = pipeline.Request("Test - Conflict", str(dest), cu_micro=4_000_000, phone="demo")
    if occupied == "local":
        dest.mkdir()
        (dest / "report.json").write_text("{}")
    elif occupied == "drive":
        fake.files[remote.destination(request.name)] = {"test": b"keep"}
    else:
        handset.roots.add(phone.destination(request.name))
    cleanup = []
    monkeypatch.setattr(pipeline, "recover_interrupted", lambda: cleanup.append(True))
    monkeypatch.setattr(pipeline, "_locate", lambda *args: pytest.fail("reached acquisition"))
    with State(tmp_path / "state") as state:
        with pytest.raises(FileExistsError, match="refusing to overwrite"):
            pipeline.process(state, request, drive_client=remote, phone_client=phone)
        job, = state.jobs()
        assert job["attempts"] == 0 and not any(job["exposure_micro"].values())
    assert cleanup == [True] and not fake.calls["copy"] and not handset.pushes


def test_local_partial_write_then_resume_does_not_recopy_verified_files(tmp_path, package, monkeypatch):
    root, hashes = package
    dest = tmp_path / "published"
    calls = Counter()
    copy = delivery.shutil.copyfile
    def flaky(src, dst):
        calls[src] += 1
        copy(src, dst)
        if sum(calls.values()) == 3:
            raise InterruptedError
    monkeypatch.setattr(delivery.shutil, "copyfile", flaky)
    with pytest.raises(InterruptedError):
        delivery.local_copy(root, dest, hashes)
    assert not dest.exists()
    delivery.local_copy(root, dest, hashes)
    assert delivery.same_tree(dest, hashes)
    assert sorted(calls.values()) == [1]*(len(hashes)-1) + [2]


def test_unsafe_remote_paths_and_staging_links(tmp_path, package):
    root, hashes = package
    with pytest.raises(ValueError):
        delivery.Drive("other:directory", binary="mock")
    with pytest.raises(delivery.drive.DriveError):
        delivery.Drive("gdrive:../escape", binary="mock")
    assert "/" not in delivery.component("a/b$()")
    (tmp_path / "target").symlink_to(root)
    with pytest.raises(FileExistsError):
        delivery.local_copy(root, tmp_path / "target", hashes)


def test_pinned_drive_intake_resumes_only_missing_bytes_and_verifies_md5(tmp_path):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "none"))
        audio.writeframes(bytes(16000))
    remote = {"orig/01.wav": stream.getvalue(), "orig/02.wav": stream.getvalue(),
              "orig/02.lrc": b"[00:00.00]example", "unrelated.bin": b"ignored"}
    ops, copies = Counter(), []
    label = "An Artist - One"

    def run(cmd, **kwargs):
        op, uri = cmd[1:3]
        ops[op] += 1
        if op == "lsjson" and "--dirs-only" in cmd:
            assert uri == "gdrive:private/intake"
            return completed([{"Name": label, "IsDir": True}])
        assert uri == "gdrive:private/intake/" + label
        if op == "lsjson":
            return completed([{"Path": path, "Size": len(data), "Hashes": {
                              "md5": md5(data, usedforsecurity=False).hexdigest()}}
                              for path, data in remote.items()])
        assert op == "copy" and "--checksum" in cmd
        names = Path(cmd[cmd.index("--files-from-raw") + 1]).read_text().splitlines()
        for name in names:
            copies.append(name)
            dest = Path(cmd[3]) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(remote[name])
            if len(copies) == 1:
                (dest.parent / "02.wav.aaff1234.partial").write_bytes(b"partial")
                raise InterruptedError
        return completed()

    client = delivery.Drive("gdrive:private", binary="mock-rclone", runner=run)
    request = pipeline.Request(label, str(tmp_path / "out"), library=str(tmp_path / "empty"))

    def attempt():
        with State(tmp_path / "state") as state, state.run(asdict(request)) as job:
            return pipeline._locate(state, job, request, client)

    with pytest.raises(InterruptedError):
        attempt()
    root, tracks, audit, _ = attempt()
    assert audit["origin"] == "drive" and len(tracks) == 2 and root.name == "orig"
    assert attempt()[0] == root and ops == {"lsjson": 2, "copy": 2}
    assert sorted(copies) == sorted(k for k in remote if k.startswith("orig/"))
    manifest = client.intake_manifest(label)
    remote["orig/02.wav"] = b"A"*len(remote["orig/02.wav"])
    with pytest.raises(ValueError, match="failed verification"):
        client.pull(label, manifest, tmp_path / "bad")
    remote["orig/../secret.wav"] = b"never transfer"
    with pytest.raises(delivery.drive.DriveError):
        client.intake_manifest(label)
