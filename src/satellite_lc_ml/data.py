"""Lightcurve validation and portable JSONL export."""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = 1
MIN_OBSERVATIONS = 10


class CurveExportError(ValueError):
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def normalize_status(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if math.isfinite(float(value)) and value in (0, 1):
            return bool(value)
    return None


def _utc_timestamp(value: datetime) -> float:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).timestamp()


def _time_seconds(values: Any) -> np.ndarray:
    try:
        values = list(values)
    except TypeError as exc:
        raise CurveExportError("invalid_time", "date_time must be an iterable of timestamps") from exc
    if not values:
        return np.asarray([], dtype=np.float64)

    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.datetime64):
        if np.isnat(array).any():
            raise CurveExportError("invalid_time", "date_time contains missing timestamps")
        seconds = array.astype("datetime64[ns]").astype(np.int64) / 1_000_000_000
    elif all(isinstance(value, datetime) for value in values):
        seconds = np.asarray([_utc_timestamp(value) for value in values])
    else:
        try:
            seconds = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CurveExportError("invalid_time", "date_time must contain datetimes or numeric timestamps") from exc

    if not np.isfinite(seconds).all():
        raise CurveExportError("invalid_time", "date_time contains non-finite values")
    return np.asarray(seconds, dtype=np.float64)


def _numeric_array(values: Any, field: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CurveExportError(f"invalid_{field}", f"{field} must contain numeric values") from exc
    if array.ndim != 1:
        raise CurveExportError(f"invalid_{field}", f"{field} must be a one-dimensional array")
    if not np.isfinite(array).all():
        raise CurveExportError(f"invalid_{field}", f"{field} contains non-finite values")
    return array


def _isoformat(value: Any) -> str | None:
    return value.isoformat() if isinstance(value, datetime) else None


def curve_to_record(lightcurve: Any, min_observations: int = MIN_OBSERVATIONS) -> dict[str, Any]:
    """Convert one ORM row to the stable, JSON-compatible curve schema."""
    status = normalize_status(getattr(lightcurve, "stable_status", None))
    if status is None:
        raise CurveExportError("missing_status", "stable_status is missing or is not Boolean")

    try:
        confidence = float(getattr(lightcurve, "status_prob", None))
    except (TypeError, ValueError) as exc:
        raise CurveExportError("missing_confidence", "status_prob is missing or invalid") from exc
    if not math.isfinite(confidence) or not math.isclose(confidence, 100.0, abs_tol=1e-9):
        raise CurveExportError("confidence_not_100", "only status_prob == 100 is eligible for training")

    raw_times = getattr(lightcurve, "date_time", None)
    times = _time_seconds(raw_times if raw_times is not None else [])
    magnitudes = _numeric_array(getattr(lightcurve, "mag", None), "mag")
    if len(times) != len(magnitudes):
        raise CurveExportError("length_mismatch", "date_time and mag must have equal lengths")
    if len(times) < min_observations:
        raise CurveExportError("too_few_observations", f"at least {min_observations} observations are required")

    errors_value = getattr(lightcurve, "mag_err", None)
    errors = None
    if errors_value is not None:
        errors = _numeric_array(errors_value, "mag_err")
        if len(errors) != len(times):
            raise CurveExportError("length_mismatch", "mag_err must have the same length as date_time")
        if (errors <= 0).any():
            raise CurveExportError("invalid_mag_err", "mag_err values must be positive")

    order = np.argsort(times, kind="stable")
    times = times[order]
    magnitudes = magnitudes[order]
    if errors is not None:
        errors = errors[order]
    times = times - times[0]

    satellite = getattr(lightcurve, "sat", None)
    satellite_id = getattr(lightcurve, "sat_id", None)
    if satellite is not None:
        satellite_id = satellite_id if satellite_id is not None else getattr(satellite, "id", None)

    return {
        "schema_version": SCHEMA_VERSION,
        "lightcurve_id": getattr(lightcurve, "id", None),
        "satellite_id": satellite_id,
        "norad": getattr(satellite, "norad", None) if satellite is not None else None,
        "band": getattr(lightcurve, "band", None),
        "site": getattr(lightcurve, "site", None),
        "ut_start": _isoformat(getattr(lightcurve, "ut_start", None)),
        "ut_end": _isoformat(getattr(lightcurve, "ut_end", None)),
        "dt": getattr(lightcurve, "dt", None),
        "time_seconds": times.tolist(),
        "mag": magnitudes.tolist(),
        "mag_err": errors.tolist() if errors is not None else None,
        "stable_status": status,
        "status_prob": confidence,
    }


def database_curve_to_prediction_record(lightcurve: Any) -> dict[str, Any]:
    """Convert a database row to a prediction record without requiring its labels."""
    times = _time_seconds(getattr(lightcurve, "date_time", None))
    magnitudes = _numeric_array(getattr(lightcurve, "mag", None), "mag")
    if len(times) != len(magnitudes):
        raise CurveExportError("length_mismatch", "date_time and mag must have equal lengths")
    if len(times) < MIN_OBSERVATIONS:
        raise CurveExportError(
            "too_few_observations",
            f"at least {MIN_OBSERVATIONS} observations are required",
        )

    errors_value = getattr(lightcurve, "mag_err", None)
    errors = None
    if errors_value is not None:
        errors = _numeric_array(errors_value, "mag_err")
        if len(errors) != len(times):
            raise CurveExportError("length_mismatch", "mag_err must match date_time")

    order = np.argsort(times, kind="stable")
    times = times[order]
    magnitudes = magnitudes[order]
    if errors is not None:
        errors = errors[order]
    times = times - times[0]
    return {
        "source": "postgresql",
        "lightcurve_id": getattr(lightcurve, "id", None),
        "time_seconds": times.tolist(),
        "mag": magnitudes.tolist(),
        "mag_err": errors.tolist() if errors is not None else None,
        "geometry": {},
    }


def export_records(rows: Iterable[Any], output_path: str | Path) -> dict[str, Any]:
    """Write eligible curves and sidecars; never mutate source ORM rows."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output.with_name(f"{output.stem}.manifest.json")
    rejected_path = output.with_name(f"{output.stem}.rejected.jsonl")
    reasons: Counter[str] = Counter()
    seen = exported = 0

    with output.open("w", encoding="utf-8") as data_file, rejected_path.open("w", encoding="utf-8") as rejected_file:
        for row in rows:
            seen += 1
            try:
                record = curve_to_record(row)
            except CurveExportError as exc:
                reasons[exc.reason] += 1
                rejected_file.write(json.dumps({
                    "lightcurve_id": getattr(row, "id", None),
                    "reason": exc.reason,
                    "detail": str(exc),
                }, allow_nan=False) + "\n")
                continue
            data_file.write(json.dumps(record, allow_nan=False) + "\n")
            exported += 1

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "confidence_rule": "status_prob == 100 (confidence in assigned stable_status)",
        "seen": seen,
        "exported": exported,
        "excluded": seen - exported,
        "exclusion_reasons": dict(sorted(reasons.items())),
        "dataset": output.name,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest