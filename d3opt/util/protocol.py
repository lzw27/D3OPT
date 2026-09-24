"""Hashing and immutable run-protocol helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def protocol_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_or_validate_protocol(output_dir: Path, payload: dict[str, Any]) -> str:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "protocol.json"
    digest = protocol_digest(payload)
    document = {"digest": digest, "protocol": payload}
    if path.exists():
        stored = json.loads(path.read_text())
        if stored.get("digest") != digest:
            raise ValueError(
                "existing progress uses a different protocol; choose an empty "
                "output directory or remove the obsolete output"
            )
        return digest
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True, default=json_default) + "\n"
    )
    return digest
