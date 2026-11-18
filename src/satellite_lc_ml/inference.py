"""Inference helpers for source-aware LightGBM artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .features import extract_source_features
from .synth import _load_csv


def _probabilities_by_name(
    model: Any,
    features: np.ndarray,
    names: list[str] | tuple[str, ...],
) -> dict[str, float]:
    probabilities = model.predict_proba(features)[0]
    return {
        names[int(class_label)]: float(probability * 100.0)
        for class_label, probability in zip(model.classes_, probabilities, strict=True)
    }


def predict_record(
    record: dict[str, Any],
    model_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Predict state and applicable auxiliary targets for one normalized curve."""
    feature_names = model_artifact.get("feature_names")
    class_names = model_artifact.get("class_names")
    state_model = model_artifact.get("model")
    target_models = model_artifact.get("target_models", {})
    if (
        not isinstance(feature_names, list)
        or not all(isinstance(name, str) for name in feature_names)
        or not isinstance(class_names, list)
        or not all(isinstance(name, str) for name in class_names)
        or not isinstance(target_models, Mapping)
        or state_model is None
    ):
        raise ValueError("Invalid source-aware model artifact")

    extracted = extract_source_features(record)
    missing_features = [name for name in feature_names if name not in extracted]
    if missing_features:
        raise ValueError("Input is missing model features: " + ", ".join(missing_features))
    feature_vector = np.asarray(
        [[extracted[name] for name in feature_names]],
        dtype=np.float64,
    )
    state_probabilities = _probabilities_by_name(
        state_model, feature_vector, class_names
    )
    predicted_state = max(state_probabilities, key=state_probabilities.get)
    target_predictions: dict[str, Any] = {
        "spin_period_s": None,
        "precession_active": None,
        "precession_angle_deg": None,
        "precession_period_s": None,
        "body_shape": None,
        "solar_panel_count": None,
    }

    if predicted_state == "Rotating":
        spin_model = target_models.get("spin_period_s")
        if spin_model is not None:
            target_predictions["spin_period_s"] = {
                "estimate": float(spin_model.predict(feature_vector)[0]),
                "unit": "s",
            }

        precession_model = target_models.get("precession_active")
        if precession_model is not None:
            precession_probabilities = _probabilities_by_name(
                precession_model,
                feature_vector,
                ["inactive", "active"],
            )
            precession_active = (
                precession_probabilities.get("active", 0.0)
                >= precession_probabilities.get("inactive", 0.0)
            )
            target_predictions["precession_active"] = {
                "predicted": precession_active,
                "probabilities_percent": precession_probabilities,
            }
            if precession_active:
                for target_name, unit in (
                    ("precession_angle_deg", "deg"),
                    ("precession_period_s", "s"),
                ):
                    target_model = target_models.get(target_name)
                    if target_model is not None:
                        target_predictions[target_name] = {
                            "estimate": float(target_model.predict(feature_vector)[0]),
                            "unit": unit,
                        }

    body_shape_model = target_models.get("body_shape")
    if body_shape_model is not None:
        shape_probabilities = {
            shape: _probabilities_by_name(classifier, feature_vector, ["absent", "present"])
            ["present"]
            for shape, classifier in body_shape_model["classifiers"].items()
        }
        target_predictions["body_shape"] = {
            "predicted": sorted(
                shape for shape, probability in shape_probabilities.items()
                if probability >= 50.0
            ),
            "probabilities_percent": shape_probabilities,
        }

    panel_model = target_models.get("solar_panel_count")
    if panel_model is not None:
        panel_probabilities = _probabilities_by_name(
            panel_model,
            feature_vector,
            [str(value) for value in panel_model.classes_],
        )
        predicted_count = max(
            panel_probabilities,
            key=panel_probabilities.get,
        )
        target_predictions["solar_panel_count"] = {
            "predicted": int(predicted_count),
            "probabilities_percent": {
                str(count): probability
                for count, probability in panel_probabilities.items()
            },
        }

    return {
        "predicted_state": predicted_state,
        "state_probabilities_percent": state_probabilities,
        "conditional_predictions": target_predictions,
        "probability_note": (
            "Percentages are LightGBM predict_proba scores and have not been calibrated."
        ),
    }


def predict_synthetic_csv(
    csv_path: str | Path,
    model_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Predict from one generator CSV without requiring its truth-label sidecar."""
    path = Path(csv_path)
    columns = _load_csv(path)
    times = columns.pop("time_from_start_s")
    record = {
        "source": "synthetic",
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
    }
    return predict_record(record, model_artifact)


def load_model_artifact(path: str | Path) -> dict[str, Any]:
    """Load a trusted source-aware joblib model artifact."""
    from joblib import load

    artifact = load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Model artifact must contain a dictionary")
    return artifact
