"""Feature extraction for irregularly sampled satellite light curves."""

from __future__ import annotations

from typing import Any

import numpy as np


_DEFAULT_MAGNITUDE_ERROR_MAG = 0.05


def extract_features(record: dict[str, Any]) -> dict[str, float]:
    """Extract package features plus compact cadence/shape statistics."""
    import light_curve as licu

    times = np.asarray(record["time_seconds"], dtype=np.float64)
    magnitudes = np.asarray(record["mag"], dtype=np.float64)
    supplied_errors = record.get("mag_err")
    has_errors = supplied_errors is not None
    errors = np.asarray(supplied_errors, dtype=np.float64) if has_errors else np.ones_like(magnitudes)
    if times.ndim != 1 or magnitudes.ndim != 1 or len(times) != len(magnitudes):
        raise ValueError("time_seconds and mag must be one-dimensional arrays of equal length")
    if len(times) < 10 or not np.isfinite(times).all() or not np.isfinite(magnitudes).all():
        raise ValueError("curve must contain at least 10 finite time and magnitude values")
    if errors.ndim != 1 or len(errors) != len(magnitudes) or not np.isfinite(errors).all() or (errors <= 0).any():
        raise ValueError("mag_err must be positive, finite, and match mag")

    extractor = licu.Extractor(
        licu.Amplitude(),
        licu.BeyondNStd(nstd=1),
        licu.LinearFit(),
    )
    package_values = np.asarray(extractor(times, magnitudes, errors), dtype=np.float64).reshape(-1)
    if len(package_values) != len(extractor.names):
        raise ValueError("light-curve returned a feature count that does not match extractor.names")

    deltas = np.diff(times)
    cadence_median = float(np.median(deltas)) if len(deltas) else 0.0
    centered_times = times - times[0]
    slope = float(np.polyfit(centered_times, magnitudes, 1)[0]) if np.ptp(centered_times) > 0 else 0.0
    median = float(np.median(magnitudes))
    features = {
        f"light_curve_{name}": float(value)
        for name, value in zip(extractor.names, package_values, strict=True)
    }
    features.update({
        "n_observations": float(len(magnitudes)),
        "duration_seconds": float(np.ptp(times)),
        "median_cadence_seconds": cadence_median,
        "max_gap_ratio": float(np.max(deltas) / cadence_median) if cadence_median > 0 else 0.0,
        "magnitude_std": float(np.std(magnitudes)),
        "magnitude_mad": float(np.median(np.abs(magnitudes - median))),
        "magnitude_range_p95_p05": float(np.quantile(magnitudes, 0.95) - np.quantile(magnitudes, 0.05)),
        "magnitude_trend_per_second": slope,
        "mag_err_available": float(has_errors),
    })
    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("feature extraction produced non-finite values")
    return features


def extract_source_features(record: dict[str, Any]) -> dict[str, float]:
    """Extract common signal and geometry features without reading target metadata."""
    import light_curve as licu

    source = record.get("source")
    times = np.asarray(record["time_seconds"], dtype=np.float64)
    if source == "synthetic":
        flux = record["flux"]
        signal = np.asarray(flux["relative_flux_noisy"], dtype=np.float64)
        raw_errors = np.asarray(flux["noise_sigma"], dtype=np.float64)
        has_errors = True
        geometry = record.get("geometry", {})
    elif source == "postgresql":
        magnitudes = np.asarray(record["mag"], dtype=np.float64)
        signal = np.power(10.0, -0.4 * (magnitudes - np.min(magnitudes)))
        supplied_errors = record.get("mag_err")
        has_errors = supplied_errors is not None
        if has_errors:
            magnitude_errors = np.asarray(supplied_errors, dtype=np.float64)
        else:
            magnitude_errors = np.full_like(signal, _DEFAULT_MAGNITUDE_ERROR_MAG)
        raw_errors = signal * (0.4 * np.log(10.0) * magnitude_errors)
        geometry = record.get("geometry", {})
    else:
        raise ValueError(f"Unsupported training source: {source!r}")

    if (
        times.ndim != 1
        or signal.ndim != 1
        or len(times) != len(signal)
        or len(times) < 10
        or not np.isfinite(times).all()
        or not np.isfinite(signal).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("curve must contain at least 10 finite, ordered time and signal values")
    if raw_errors.ndim != 1 or len(raw_errors) != len(signal) or not np.isfinite(raw_errors).all():
        raise ValueError("measurement uncertainties must be finite and match the signal")
    positive_errors = raw_errors[raw_errors > 0]
    safe_errors = np.where(
        raw_errors > 0,
        raw_errors,
        float(np.median(positive_errors)) if len(positive_errors) else 1.0,
    )

    extractor = licu.Extractor(
        licu.Amplitude(),
        licu.BeyondNStd(nstd=1),
        licu.LinearFit(),
    )
    package_values = np.asarray(extractor(times, signal, safe_errors), dtype=np.float64).reshape(-1)
    if len(package_values) != len(extractor.names):
        raise ValueError("light-curve returned a feature count that does not match extractor.names")

    deltas = np.diff(times)
    median_cadence = float(np.median(deltas))
    median_signal = float(np.median(signal))
    features = {
        f"light_curve_{name}": float(value)
        for name, value in zip(extractor.names, package_values, strict=True)
    }
    features.update({
        "n_observations": float(len(signal)),
        "duration_seconds": float(np.ptp(times)),
        "median_cadence_seconds": median_cadence,
        "max_gap_ratio": float(np.max(deltas) / median_cadence),
        "signal_std": float(np.std(signal)),
        "signal_mad": float(np.median(np.abs(signal - median_signal))),
        "signal_range_p95_p05": float(np.quantile(signal, 0.95) - np.quantile(signal, 0.05)),
        "signal_trend_per_second": float(np.polyfit(times - times[0], signal, 1)[0]),
        "measurement_errors_available": float(has_errors),
    })

    geometry_features = {
        "range_m": "range_m",
        "phase_angle_deg": "phase_angle_deg",
        "elevation_deg": "elevation_deg",
        "solar_illumination_fraction": "solar_illumination_fraction",
        "eclipsed": "eclipsed",
        "visible": "visible",
    }
    geometry_available = bool(geometry)
    features["geometry_available"] = float(geometry_available)
    for feature_name, field_name in geometry_features.items():
        values = np.asarray(geometry.get(field_name, []), dtype=np.float64)
        if len(values) and (
            values.ndim != 1 or len(values) != len(signal) or not np.isfinite(values).all()
        ):
            raise ValueError(f"geometry field {field_name} must be finite and match the signal")
        features[f"geometry_{feature_name}_available"] = float(len(values) > 0)
        if len(values):
            features[f"geometry_{feature_name}_mean"] = float(np.mean(values))
            features[f"geometry_{feature_name}_std"] = float(np.std(values))
        else:
            features[f"geometry_{feature_name}_mean"] = 0.0
            features[f"geometry_{feature_name}_std"] = 0.0
    for shadow_state in ("sunlit", "penumbra", "umbra"):
        states = geometry.get("shadow_state", [])
        if states and len(states) != len(signal):
            raise ValueError("geometry field shadow_state must match the signal")
        features["geometry_shadow_state_available"] = float(bool(states))
        features[f"geometry_shadow_{shadow_state}_fraction"] = (
            float(sum(value == shadow_state for value in states) / len(signal))
            if states else 0.0
        )

    if not all(np.isfinite(value) for value in features.values()):
        raise ValueError("feature extraction produced non-finite values")
    return features