"""Configuration for selecting training data sources."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingSourceConfig:
    database_enabled: bool
    synthetic_enabled: bool
    synthetic_dirs: tuple[Path, ...]


def _parse_bool(name: str, value: str) -> bool:
    normalized = value.strip().casefold()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"{name} must be 'true' or 'false'")


def is_database_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Parse LC_DB without validating unrelated training source settings."""
    values = os.environ if environ is None else environ
    return _parse_bool("LC_DB", values.get("LC_DB", "false"))


def load_lgbm_n_jobs(environ: Mapping[str, str] | None = None) -> int:
    """Parse the LightGBM worker count, defaulting to one worker."""
    values = os.environ if environ is None else environ
    raw_value = values.get("LC_LGBM_N_JOBS", "1")
    try:
        n_jobs = int(raw_value)
    except ValueError as exc:
        raise ValueError("LC_LGBM_N_JOBS must be -1 or a positive integer") from exc
    if n_jobs == 0 or n_jobs < -1:
        raise ValueError("LC_LGBM_N_JOBS must be -1 or a positive integer")
    return n_jobs


def _parse_synthetic_dirs(value: str | None) -> tuple[Path, ...]:
    if value is None or not value.strip():
        return ()
    try:
        raw_dirs = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("LC_SYNTH_DIR must be a JSON array of directory paths") from exc
    if not isinstance(raw_dirs, list) or any(
        not isinstance(directory, str) or not directory.strip()
        for directory in raw_dirs
    ):
        raise ValueError("LC_SYNTH_DIR must be a JSON array of non-empty directory paths")
    return tuple(Path(directory) for directory in raw_dirs)


def load_training_source_config(
    environ: Mapping[str, str] | None = None,
) -> TrainingSourceConfig:
    """Parse and validate source-selection settings from the environment."""
    values = os.environ if environ is None else environ
    database_enabled = is_database_enabled(values)
    synthetic_enabled = _parse_bool("LC_SYNTH", values.get("LC_SYNTH", "false"))
    if not database_enabled and not synthetic_enabled:
        raise ValueError("At least one training source must be enabled (LC_DB or LC_SYNTH)")
    if database_enabled and not synthetic_enabled:
        raise ValueError("LC_DB=true requires LC_SYNTH=true; PostgreSQL is an additional source")

    synthetic_dirs = _parse_synthetic_dirs(values.get("LC_SYNTH_DIR"))
    if synthetic_enabled:
        if not synthetic_dirs:
            raise ValueError("LC_SYNTH_DIR must contain at least one directory when LC_SYNTH=true")
        missing_dirs = [directory for directory in synthetic_dirs if not directory.is_dir()]
        if missing_dirs:
            paths = ", ".join(str(directory) for directory in missing_dirs)
            raise ValueError(f"LC_SYNTH_DIR contains paths that are not directories: {paths}")

    return TrainingSourceConfig(
        database_enabled=database_enabled,
        synthetic_enabled=synthetic_enabled,
        synthetic_dirs=synthetic_dirs,
    )
