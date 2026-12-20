"""Atomic NPY storage with integrity-checked JSON sidecars."""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..dataset.validation import file_hash


@contextmanager
def atomic_write(path, overwrite=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_write(path) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))


def validate_array(array, settings):
    if array.shape != tuple(settings["shape"]) or array.dtype != np.dtype(settings["storage_dtype"]):
        raise ValueError(f"Unexpected {settings['kind']} shape or dtype: {array.shape}, {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError("Non-finite feature values")
    if settings["kind"] == "text":
        tolerance = 1e-3 if array.dtype == np.float16 else 1e-5
        if abs(float(np.linalg.norm(array.astype(np.float32))) - 1) > tolerance:
            raise ValueError("Text embedding must have unit L2 norm")


def save_feature(path, key, array, settings):
    stored = np.asarray(array, dtype=settings["storage_dtype"])
    validate_array(stored, settings)
    with atomic_write(path) as stream:
        np.save(stream, stored, allow_pickle=False)
    metadata = {"key": key, "settings": settings, "sha256": file_hash(path)}
    write_json(path.with_suffix(".json"), metadata)


def load_feature(path, key, settings):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("key") != key or metadata.get("settings") != settings:
        raise ValueError(f"Feature identity mismatch: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature: {path}")
    if file_hash(path) != metadata.get("sha256"):
        raise ValueError(f"Feature checksum mismatch: {path}")
    array = np.load(path, allow_pickle=False)
    if not isinstance(array, np.ndarray):
        raise ValueError(f"Expected NPY array: {path}")
    validate_array(array, settings)
    return array
