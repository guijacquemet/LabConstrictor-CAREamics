"""A ``careamics_run.json`` file beside every output, so each result can be traced to its inputs and settings.

New in this port (upstream kept only a ``requirements.txt``). The file is versioned and written atomically.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import labconstrictor_careamics
from labconstrictor_careamics.data import move_into_place
from labconstrictor_careamics.environment import EnvironmentInfo

RUN_FILE = "careamics_run.json"
RUN_FILE_VERSION = 1
PORT_OF = "ZeroCostDL4Mic Noise2Void 2D 1.16.2 and CARE 2D 1.15.3"


def file_digest(path: Path) -> str:
    """Return the SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _plain(value: object) -> object:
    """Return *value* as JSON-ready data (dataclasses, paths and tuples included)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def write_json(path: Path, record: dict[str, Any]) -> Path:
    """Write *record* as indented JSON, atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
        json.dump(_plain(record), stream, indent=2, sort_keys=True)
        stream.write("\n")
    move_into_place(temporary, path)
    return path


def write_run_file(
    folder: Path, step: str, settings: dict[str, Any], inputs: list[Path], environment: EnvironmentInfo
) -> Path:
    """Write ``<folder>/careamics_run.json``: what ran, with which settings, on which files (with digests)."""
    record = {
        "run_file_version": RUN_FILE_VERSION,
        "step": step,
        "created": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "labconstrictor_careamics_version": labconstrictor_careamics.__version__,
        "port_of": PORT_OF,
        "settings": settings,
        "inputs": [{"file": Path(path).name, "sha256": file_digest(path)} for path in sorted(inputs)],
        "environment": environment,
    }
    return write_json(Path(folder) / RUN_FILE, record)


def read_run_file(folder: Path) -> dict[str, Any]:
    """Return the run file of *folder*.

    Raises
    ------
    ValueError
        If the file was written by another version of the format.
    """
    record = json.loads((Path(folder) / RUN_FILE).read_text(encoding="utf-8"))
    if record.get("run_file_version") != RUN_FILE_VERSION:
        raise ValueError(
            f"{Path(folder) / RUN_FILE} has format version {record.get('run_file_version')}; this version reads 1"
        )
    return record
