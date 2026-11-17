"""Load and validate synthetic light curves and their metadata sidecars."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


MIN_SYNTHETIC_OBSERVATIONS = 10
NUMERIC_COLUMNS = (
    "time_from_start_s",
    "range_m",
    "azimuth_deg",
    "elevation_deg",
    "phase_angle_deg",
    "solar_illumination_fraction",
    "render_flux_linear_rgb",
    "flux_with_range_correction",
    "relative_flux",
    "relative_flux_noisy",
    "noise_sigma",
)
FLAG_COLUMNS = ("visible", "eclipsed")
REQUIRED_COLUMNS = (*NUMERIC_COLUMNS, *FLAG_COLUMNS, "shadow_state")


class SyntheticRecordError(ValueError):
    """A synthetic curve that cannot be used for training."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class SyntheticLoadResult:
    records: list[dict[str, Any]]
    files_seen: int
    files_loaded: int
    rejections: list[dict[str, str]]

    @property
    def exclusion_reasons(self) -> dict[str, int]:
        return dict(sorted(Counter(
            rejection["reason"] for rejection in self.rejections
        ).items()))


def _number(value: str | None, field: str, row_number: int) -> float:
    try:
        number = float(value) if value is not None else math.nan
    except (TypeError, ValueError) as exc:
        raise SyntheticRecordError(
            "invalid_csv_value", f"{field} is not numeric on CSV row {row_number}"
        ) from exc
    if not math.isfinite(number):
        raise SyntheticRecordError(
            "invalid_csv_value", f"{field} is not finite on CSV row {row_number}"
        )
    return number


def _flag(value: str | None, field: str, row_number: int) -> bool:
    if value == "0":
        return False
    if value == "1":
        return True
    raise SyntheticRecordError(
        "invalid_csv_value", f"{field} must be 0 or 1 on CSV row {row_number}"
    )


def _required_object(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SyntheticRecordError("invalid_metadata", f"{field} must be a JSON object")
    return value


def _metadata_number(
    metadata: dict[str, Any],
    field: str,
    *,
    minimum: float | None = None,
) -> float:
    value = metadata.get(field)
    if isinstance(value, bool):
        raise SyntheticRecordError("invalid_metadata", f"{field} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SyntheticRecordError("invalid_metadata", f"{field} must be numeric") from exc
    if not math.isfinite(number) or (minimum is not None and number <= minimum):
        raise SyntheticRecordError("invalid_metadata", f"{field} is outside its valid range")
    return number


def _state_and_targets(metadata: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    attitude = _required_object(metadata.get("attitude"), "attitude")
    tumbling_active = attitude.get("tumbling_active")
    rotating = attitude.get("rotating")
    if not isinstance(tumbling_active, bool) or not isinstance(rotating, bool):
        raise SyntheticRecordError(
            "invalid_attitude", "attitude.rotating and attitude.tumbling_active must be Boolean"
        )

    render = _required_object(metadata.get("render"), "render")
    body_shape = render.get("body_shape")
    if body_shape is not None and (
        not isinstance(body_shape, list)
        or not body_shape
        or any(not isinstance(shape, str) or not shape.strip() for shape in body_shape)
    ):
        raise SyntheticRecordError(
            "invalid_metadata", "render.body_shape must be a non-empty list of strings"
        )
    panel_count = render.get("solar_panel_count")
    if panel_count is not None and (
        isinstance(panel_count, bool) or not isinstance(panel_count, int) or panel_count < 0
    ):
        raise SyntheticRecordError(
            "invalid_metadata", "render.solar_panel_count must be a non-negative integer"
        )

    targets: dict[str, Any] = {
        "spin_period_s": None,
        "precession_active": None,
        "precession_angle_deg": None,
        "precession_period_s": None,
        "body_shape": body_shape,
        "solar_panel_count": panel_count,
    }
    if tumbling_active:
        state = "Rotating (Tumbling)"
    elif not rotating:
        state = "Stable"
    else:
        state = "Rotating"
        targets["spin_period_s"] = _metadata_number(
            attitude, "spin_period_s", minimum=0.0
        )
        precession_active = attitude.get("precession_active")
        if not isinstance(precession_active, bool):
            raise SyntheticRecordError(
                "invalid_attitude", "attitude.precession_active must be Boolean for rotating curves"
            )
        targets["precession_active"] = precession_active
        if precession_active:
            targets["precession_angle_deg"] = _metadata_number(
                attitude, "precession_angle_deg", minimum=0.0
            )
            targets["precession_period_s"] = _metadata_number(
                attitude, "precession_period_s", minimum=0.0
            )
    return state, targets


def _load_metadata(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SyntheticRecordError(
            "missing_sidecar", f"metadata sidecar not found: {path.name}"
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SyntheticRecordError(
            "invalid_metadata_json", f"cannot read metadata sidecar: {exc}"
        ) from exc
    return _required_object(metadata, "sidecar")


def _load_csv(path: Path) -> dict[str, list[Any]]:
    try:
        source = path.open(newline="", encoding="utf-8")
    except OSError as exc:
        raise SyntheticRecordError("unreadable_csv", str(exc)) from exc

    columns: dict[str, list[Any]] = {name: [] for name in REQUIRED_COLUMNS}
    with source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise SyntheticRecordError("missing_csv_header", "CSV has no header row")
        missing_columns = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames))
        if missing_columns:
            raise SyntheticRecordError(
                "missing_csv_columns", "missing columns: " + ", ".join(missing_columns)
            )
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise SyntheticRecordError("duplicate_csv_columns", "CSV contains duplicate column names")

        try:
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise SyntheticRecordError(
                        "invalid_csv_row", f"unexpected extra values on CSV row {row_number}"
                    )
                for name in NUMERIC_COLUMNS:
                    columns[name].append(_number(row.get(name), name, row_number))
                for name in FLAG_COLUMNS:
                    columns[name].append(_flag(row.get(name), name, row_number))
                shadow_state = row.get("shadow_state")
                if shadow_state not in {"sunlit", "penumbra", "umbra"}:
                    raise SyntheticRecordError(
                        "invalid_csv_value",
                        f"shadow_state is invalid on CSV row {row_number}",
                    )
                columns["shadow_state"].append(shadow_state)
        except csv.Error as exc:
            raise SyntheticRecordError("invalid_csv", str(exc)) from exc

    count = len(columns["time_from_start_s"])
    if count < MIN_SYNTHETIC_OBSERVATIONS:
        raise SyntheticRecordError(
            "too_few_observations",
            f"at least {MIN_SYNTHETIC_OBSERVATIONS} samples are required; found {count}",
        )
    times = columns["time_from_start_s"]
    if any(right <= left for left, right in zip(times, times[1:])):
        raise SyntheticRecordError(
            "invalid_time", "time_from_start_s must be strictly increasing"
        )
    if any(value <= 0 for value in columns["range_m"]):
        raise SyntheticRecordError("invalid_geometry", "range_m must be positive")
    if any(not 0 <= value <= 1 for value in columns["solar_illumination_fraction"]):
        raise SyntheticRecordError(
            "invalid_geometry", "solar_illumination_fraction must be between 0 and 1"
        )
    if any(value < 0 for value in columns["noise_sigma"]):
        raise SyntheticRecordError("invalid_uncertainty", "noise_sigma must be non-negative")
    if any(not -90 <= value <= 90 for value in columns["elevation_deg"]):
        raise SyntheticRecordError("invalid_geometry", "elevation_deg must be between -90 and 90")
    if any(not 0 <= value <= 180 for value in columns["phase_angle_deg"]):
        raise SyntheticRecordError("invalid_geometry", "phase_angle_deg must be between 0 and 180")
    return columns


def _load_curve(csv_path: Path) -> dict[str, Any]:
    metadata_path = csv_path.with_suffix(".json")
    metadata = _load_metadata(metadata_path)
    columns = _load_csv(csv_path)
    model = metadata.get("model")
    if not isinstance(model, str) or not model.strip():
        raise SyntheticRecordError("invalid_metadata", "model must be a non-empty path string")
    curve_index = metadata.get("curve_index")
    seed = metadata.get("seed")
    dataset_run_key = metadata.get("dataset_run_key")
    if isinstance(curve_index, bool) or not isinstance(curve_index, int):
        raise SyntheticRecordError("invalid_metadata", "curve_index must be an integer")
    if isinstance(seed, bool) or not isinstance(seed, (str, int)):
        raise SyntheticRecordError("invalid_metadata", "seed must be a string or integer")
    if dataset_run_key is not None and (
        not isinstance(dataset_run_key, str) or not dataset_run_key.strip()
    ):
        raise SyntheticRecordError("invalid_metadata", "dataset_run_key must be a non-empty string")

    state, targets = _state_and_targets(metadata)
    times = columns.pop("time_from_start_s")
    return {
        "source": "synthetic",
        "source_file": str(csv_path),
        "sidecar_file": str(metadata_path),
        "time_seconds": [time - times[0] for time in times],
        "geometry": {
            name: columns[name]
            for name in (
                "range_m",
                "azimuth_deg",
                "elevation_deg",
                "phase_angle_deg",
                "visible",
                "eclipsed",
                "shadow_state",
                "solar_illumination_fraction",
            )
        },
        "flux": {
            name: columns[name]
            for name in (
                "render_flux_linear_rgb",
                "flux_with_range_correction",
                "relative_flux",
                "relative_flux_noisy",
                "noise_sigma",
            )
        },
        "state_label": state,
        "targets": targets,
        "group": {
            "model": Path(model).stem,
            "dataset_run_key": dataset_run_key,
            "seed": seed,
        },
    }


def load_synthetic_records(
    directories: Iterable[str | Path],
) -> SyntheticLoadResult:
    """Load top-level CSV files and their same-stem JSON sidecars."""
    csv_paths = sorted({
        path.resolve()
        for directory in directories
        for path in Path(directory).glob("*.csv")
    })
    if not csv_paths:
        raise ValueError("No synthetic CSV files found in the configured directories")

    records: list[dict[str, Any]] = []
    rejections: list[dict[str, str]] = []
    for csv_path in csv_paths:
        try:
            records.append(_load_curve(csv_path))
        except SyntheticRecordError as exc:
            rejections.append({
                "file": str(csv_path),
                "reason": exc.reason,
                "detail": str(exc),
            })
    return SyntheticLoadResult(
        records=records,
        files_seen=len(csv_paths),
        files_loaded=len(records),
        rejections=rejections,
    )
