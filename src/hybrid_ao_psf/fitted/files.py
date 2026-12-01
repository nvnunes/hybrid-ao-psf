"""File identity checks for fitted model products."""

from __future__ import annotations

import hashlib
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class CalibrationFile:
    """One resolved calibration file and its SHA-256 checksum.

    Attributes:
        path: Absolute manifest, array file or NGS metric file path.
        sha256: Lowercase 64-character SHA-256 digest of accepted bytes.
    """

    path: Path
    sha256: str

    def __post_init__(self):
        object.__setattr__(self, "path", Path(self.path).expanduser().resolve())
        if not isinstance(self.sha256, str) or not re.fullmatch(
            "[0-9a-f]{64}", self.sha256
        ):
            raise ValueError("sha256 must be a lowercase SHA-256 digest")

    def verify(self) -> None:
        """Reject missing or changed file bytes, without loading native/model code."""
        with self._open_verified():
            pass

    @contextmanager
    def _open_verified(self):
        """Hash and read one open file, rejecting replacement or writes during use."""
        with self.path.open("rb") as stream:
            before = _file_revision(os.fstat(stream.fileno()))
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"Calibration file content changed: {self.path}")
            stream.seek(0)
            yield stream
            if _file_revision(self.path.stat()) != before:
                raise ValueError(f"Calibration file content changed: {self.path}")


def _file_revision(info: os.stat_result) -> tuple[int, int, int, int, int]:
    """Identify the opened file and detect writes, even after resetting mtime."""
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class CalibrationModelFiles:
    """Manifest and array files for one calibrated model, with their checksums.

    Attributes:
        manifest: Path and checksum of the JSON manifest.
        array_files: Paths and checksums of numerical files, empty for JSON-only.

    Runtime loaders validate each scientific schema separately. Orchestration
    can retain these paths and checksums and verify the files before execution,
    without knowing private model schema fields or constructing native adapters.
    """

    manifest: CalibrationFile
    array_files: tuple[CalibrationFile, ...] = ()

    def __post_init__(self):
        if (
            not isinstance(self.manifest, CalibrationFile)
            or self.manifest.path.suffix != ".json"
        ):
            raise ValueError("manifest must identify a JSON file")
        values = tuple(self.array_files)
        if any(not isinstance(value, CalibrationFile) for value in values):
            raise TypeError("array_files must contain CalibrationFile values")
        paths = [self.manifest.path, *(value.path for value in values)]
        if len(set(paths)) != len(paths):
            raise ValueError("model file paths must be distinct")
        object.__setattr__(self, "array_files", values)

    def verify(self) -> None:
        """Verify the manifest and array files before loading for execution."""
        self.manifest.verify()
        for array_file in self.array_files:
            array_file.verify()


def read_calibration_model_files(path: str | Path) -> CalibrationModelFiles:
    """Read a model manifest and verify its referenced array file.

    Shared fitted schemas use array_file and array_file_sha256 together, or
    neither for JSON-only products. This checks file contents, not the scientific
    schema, coefficients, units or ranges; each fitted loader validates those.
    Changed manifest bytes during the read or mismatched array file digests raise.

    Args:
        path: Path to the calibrated model’s JSON manifest.

    Returns:
        The resolved manifest and optional array file paths with their
        SHA-256 digests.

    Raises:
        FileNotFoundError: If the manifest or array file is missing.
        TypeError: If the manifest does not contain an object.
        ValueError: If the path, manifest fields or checksum is invalid.
    """
    _, model_files = _read_calibration_manifest(path)
    model_files.verify()
    return model_files


def _read_calibration_manifest(path: str | Path) -> tuple[dict, CalibrationModelFiles]:
    """Read manifest bytes and validate file declarations for verification or loading."""
    path = Path(path).expanduser().resolve()
    if path.suffix != ".json":
        raise ValueError("model manifest must have a .json extension")
    raw = path.read_bytes()
    header = json.loads(raw)
    if not isinstance(header, dict):
        raise TypeError("model manifest must contain an object")
    if {"payload", "payload_sha256"} & header.keys():
        raise ValueError("Model manifest uses unsupported array file fields")
    array_files = ()
    if ("array_file" in header) != ("array_file_sha256" in header):
        raise ValueError("array_file and array_file_sha256 must appear together")
    if "array_file" in header:
        if not isinstance(header["array_file"], str) or not header["array_file"]:
            raise ValueError("array file must be a nonempty relative NPZ path")
        relative = Path(header["array_file"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.suffix != ".npz"
        ):
            raise ValueError("array file must be a relative NPZ path within the model")
        array_file = (path.parent / relative).resolve()
        if not array_file.is_relative_to(path.parent):
            raise ValueError("array file must remain within the model directory")
        array_files = (CalibrationFile(array_file, header["array_file_sha256"]),)
    return header, CalibrationModelFiles(
        CalibrationFile(path, hashlib.sha256(raw).hexdigest()), array_files
    )
