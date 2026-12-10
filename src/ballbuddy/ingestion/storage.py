"""Cloud ingestion storage and an explicit SQLite/filesystem fixture backend."""

import fcntl
import hashlib
import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


class SQLite:
    def __init__(self, path):
        self.path = path

    def query(self, sql, params=()):
        with sqlite3.connect(self.path, timeout=30) as connection:
            connection.row_factory = sqlite3.Row
            return [dict(row) for row in connection.execute(sql, params)]


class CloudflareStore:
    def __init__(self, *, r2=None, d1=None):
        from ..cloud import R2, D1

        self.r2 = r2 if r2 is not None else R2()
        self.d1 = d1 if d1 is not None else D1()

    def put(self, key, data):
        from botocore.exceptions import ClientError

        try:
            self.r2.s3.put_object(
                Bucket=self.r2.bucket,
                Key=f"{self.r2.prefix}/{key}",
                Body=data,
                Metadata={"sha256": sha256(data)},
                IfNoneMatch="*",
            )
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                raise
        if self.get(key, sha256(data)) is None:
            raise IOError("object not found after write")

    def get(self, key, expected=None):
        from botocore.exceptions import ClientError

        try:
            obj = self.r2.s3.get_object(
                Bucket=self.r2.bucket, Key=f"{self.r2.prefix}/{key}"
            )
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
                return None
            raise
        try:
            data = obj["Body"].read()
        finally:
            obj["Body"].close()
        checksum = obj["Metadata"].get("sha256")
        if sha256(data) != checksum or (expected is not None and checksum != expected):
            raise IOError("object checksum mismatch")
        return data


def _atomic_write(path, data, *, create_only=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            if create_only:
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            else:
                temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class LocalStore:
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.d1 = SQLite(self.root / "metadata.sqlite")

    def _path(self, key):
        if not re.fullmatch(r"[a-zA-Z0-9_=.-]+(?:/[a-zA-Z0-9_=.-]+)*", key) or {
            ".",
            "..",
        } & set(key.split("/")):
            raise ValueError("invalid object key")
        return self.root / "objects" / key

    def put(self, key, data):
        path = self._path(key)
        # The prefix is verified even when recovering a receipt without its D1 pointer.
        _atomic_write(path, sha256(data).encode() + b"\n" + data, create_only=True)
        if self.get(key, sha256(data)) is None:
            raise IOError("object not found after write")

    def get(self, key, expected=None):
        try:
            checksum, data = self._path(key).read_bytes().split(b"\n", 1)
        except FileNotFoundError:
            return None
        if sha256(data).encode() != checksum or (
            expected is not None and checksum != expected.encode()
        ):
            raise IOError("object checksum mismatch")
        return data


class VerifiedCache:
    """Cache only fetched/verified data; the lock bounds aggregate writes across readers."""

    def __init__(self, directory, cap=2 * 1024**3):
        if cap < 0:
            raise ValueError("negative cache cap")
        self.root, self.cap = Path(directory) / "verified-v1", cap

    def get(self, store, key, checksum):
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("invalid checksum")
        if not self.cap:
            return store.get(key, checksum)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{checksum}.blob"
        with (self.root / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file() and not path.is_symlink():
                data = path.read_bytes()
                if sha256(data) == checksum:
                    os.utime(path, None)
                    self._evict(0)
                    return data
                path.unlink()
        data = store.get(key, checksum)
        if data is not None and len(data) <= self.cap:
            with (self.root / "lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists():
                    self._evict(len(data))
                    _atomic_write(path, data)
        return data

    def _evict(self, incoming):
        entries = [
            (p.stat(), p)
            for p in self.root.iterdir()
            if re.fullmatch(r"[0-9a-f]{64}\.blob", p.name)
            and p.is_file()
            and not p.is_symlink()
        ]
        size = sum(stat.st_size for stat, _ in entries)
        for stat, path in sorted(entries, key=lambda entry: entry[0].st_mtime_ns):
            if size + incoming <= self.cap:
                break
            path.unlink()
            size -= stat.st_size
