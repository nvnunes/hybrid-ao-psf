"""Retain recent ETC calculations and package CubeSim's native files."""

from collections import OrderedDict
from pathlib import Path
from secrets import token_urlsafe
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from threading import Lock
from time import monotonic
from zipfile import ZipFile

_TEMP_ROOT = Path("/private/tmp") if Path("/private/tmp").is_dir() else None


class CalculationDownloads:
    """Keep a bounded set of immutable results under opaque download IDs."""

    def __init__(self, limit=4, idle_seconds=1800):
        self._limit = limit
        self._idle_seconds = idle_seconds
        self._entries = OrderedDict()
        self._lock = Lock()

    def _expire(self, now):
        while self._entries:
            first = next(iter(self._entries))
            if now - self._entries[first][0] < self._idle_seconds:
                break
            self._entries.popitem(last=False)

    def remember(self, result, sample):
        token = token_urlsafe(24)
        with self._lock:
            now = monotonic()
            self._expire(now)
            self._entries[token] = (now, result, sample)
            while len(self._entries) > self._limit:
                self._entries.popitem(last=False)
        return token

    def get(self, token):
        with self._lock:
            now = monotonic()
            self._expire(now)
            entry = self._entries.pop(token, None)
            if entry is None:
                return None
            _, result, sample = entry
            self._entries[token] = (now, result, sample)
            return result, sample


def open_zip(result, sample):
    """Return a readable ZIP stream and its length. The caller owns its close."""
    # The WSGI response owns the spool after the archive is ready.
    stream = SpooledTemporaryFile(max_size=8 * 1024**2, dir=_TEMP_ROOT)  # noqa: SIM115
    try:
        with (
            TemporaryDirectory(prefix="hybrid-ifu-", dir=_TEMP_ROOT) as directory,
            ZipFile(stream, "w") as archive,
        ):
            for name, product in (
                ("calculation.fits", result),
                ("mock.fits", sample),
            ):
                path = Path(directory) / name
                product.save(path)
                archive.write(path, arcname=name)
                path.unlink()
        size = stream.tell()
        stream.seek(0)
        return stream, size
    except BaseException:
        stream.close()
        raise
