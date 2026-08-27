"""Benchmark suite loading, validation, and provenance (M6).

Suites are version-controlled JSON files (default location
``benchmarks/``).  Loading is strict: any structural or semantic problem —
duplicate case ids, unknown criterion types, invalid regex patterns,
missing scripts for SCRIPTED cases, bad status values — raises
``SuiteValidationError`` **before** any case executes (§45).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from app.evaluation.models import SuiteManifest


class SuiteValidationError(Exception):
    """Raised when a benchmark suite file is structurally invalid."""


def load_suite(path: str | Path) -> tuple[SuiteManifest, str]:
    """Load and validate a suite file.

    Returns ``(manifest, sha256_of_file_bytes)``.  Raises
    :class:`SuiteValidationError` with an aggregated message on any problem.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise SuiteValidationError(f"suite file not found: {file_path}")

    raw = file_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SuiteValidationError(f"invalid JSON in {file_path}: {exc}") from exc

    try:
        manifest = SuiteManifest.model_validate(data)
    except Exception as exc:  # pydantic ValidationError → readable message
        raise SuiteValidationError(f"suite schema validation failed: {exc}") from exc

    try:
        manifest.validate_semantics()
    except ValueError as exc:
        raise SuiteValidationError(str(exc)) from exc

    return manifest, digest


def git_commit() -> str | None:
    """Best-effort repository commit SHA; ``None`` when unavailable (§44).

    Never raises — evaluations must run outside repositories too.
    """
    import logging

    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception as exc:  # noqa: BLE001 — provenance is best-effort only
        logging.getLogger("huginn.evaluation").debug(
            "git commit unavailable: %r", exc
        )
        return None


def resolve_suite_path(suite_ref: str) -> Path:
    """Resolve a suite reference to a file path.

    Accepts an explicit path, or a bare suite id like ``huginn-core-v1``
    which is resolved inside the project's ``benchmarks/`` directory.
    """
    candidate = Path(suite_ref)
    if candidate.suffix == ".json":
        return candidate
    if candidate.exists():
        return candidate
    return Path(__file__).resolve().parent.parent.parent / "benchmarks" / f"{candidate}.json"
