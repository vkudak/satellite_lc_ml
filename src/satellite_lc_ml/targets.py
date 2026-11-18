"""Fit synthetic-only conditional target models."""

from __future__ import annotations

from typing import Any

import numpy as np

REGRESSION_TARGETS = ("spin_period_s", "precession_angle_deg", "precession_period_s")
TARGET_DEFINITIONS = {
    "spin_period_s": "Synthetic Rotating records only; defined for Rotating state.",
    "precession_active": "Synthetic Rotating records only.",
    "precession_angle_deg": "Synthetic Rotating records with active precession only.",
    "precession_period_s": "Synthetic Rotating records with active precession only.",
    "body_shape": "Synthetic records only; multi-label target from render.body_shape.",
    "solar_panel_count": "Synthetic records only; discrete count from render metadata.",
}


def _target_rows(
    records: list[dict[str, Any]],
    indices: np.ndarray,
    target_name: str,
) -> tuple[np.ndarray, list[Any]]:
    selected_indices = []
    values = []
    for index in indices:
        record = records[int(index)]
        targets = record.get("targets")
        if record.get("source") != "synthetic" or not isinstance(targets, dict):
            continue
        value = targets.get(target_name)
        if value is None:
            continue
        selected_indices.append(int(index))
        values.append(value)
    return np.asarray(selected_indices, dtype=np.int64), values


def _skipped(reason: str, train_count: int = 0) -> dict[str, Any]:
    return {
        "status": "skipped",
        "reason": reason,
        "train_count": train_count,
        "test_count": 0,
    }


def _regression_metrics(
    model: Any,
    matrix: np.ndarray,
    records: list[dict[str, Any]],
    test_indices: np.ndarray,
    target_name: str,
    train_count: int,
) -> dict[str, Any]:
    indices, values = _target_rows(records, test_indices, target_name)
    metrics: dict[str, Any] = {
        "status": "trained",
        "train_count": train_count,
        "test_count": int(len(indices)),
        "mae": None,
        "rmse": None,
    }
    if len(indices):
        predictions = model.predict(matrix[indices])
        errors = predictions - np.asarray(values, dtype=np.float64)
        metrics["mae"] = float(np.mean(np.abs(errors)))
        metrics["rmse"] = float(np.sqrt(np.mean(np.square(errors))))
    return metrics


def _fit_regression_head(
    records: list[dict[str, Any]],
    matrix: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    target_name: str,
    random_seed: int,
    n_jobs: int,
) -> tuple[Any | None, dict[str, Any]]:
    from lightgbm import LGBMRegressor

    indices, values = _target_rows(records, train_indices, target_name)
    if len(indices) < 2:
        return None, _skipped("fewer than two defined training targets", len(indices))
    values = np.asarray(values, dtype=np.float64)
    if len(np.unique(values)) < 2:
        return None, _skipped("training targets have no variation", len(indices))
    model = LGBMRegressor(
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=7,
        random_state=random_seed,
        n_jobs=n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(matrix[indices], values)
    metrics = _regression_metrics(
        model, matrix, records, test_indices, target_name, len(indices)
    )
    return model, metrics


def _binary_metrics(
    truth: np.ndarray,
    predictions: np.ndarray,
    labels: list[int],
    names: list[str],
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, confusion_matrix

    matrix = confusion_matrix(truth, predictions, labels=labels)
    class_metrics = {}
    for index, name in enumerate(names):
        true_positive = int(matrix[index, index])
        support = int(np.sum(matrix[index, :]))
        predicted_count = int(np.sum(matrix[:, index]))
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        class_metrics[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    return {
        "accuracy": float(accuracy_score(truth, predictions)),
        "per_class": class_metrics,
        "confusion_matrix": matrix.tolist(),
    }


def _fit_precession_head(
    records: list[dict[str, Any]],
    matrix: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    random_seed: int,
    n_jobs: int,
) -> tuple[Any | None, dict[str, Any]]:
    from lightgbm import LGBMClassifier

    indices, values = _target_rows(records, train_indices, "precession_active")
    labels = np.asarray(values, dtype=np.int8)
    if len(indices) < 2 or set(labels.tolist()) != {0, 1}:
        return None, _skipped(
            "training targets must include active and inactive precession",
            len(indices),
        )
    model = LGBMClassifier(
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=7,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(matrix[indices], labels)
    test_rows, test_values = _target_rows(records, test_indices, "precession_active")
    metrics: dict[str, Any] = {
        "status": "trained",
        "train_count": int(len(indices)),
        "test_count": int(len(test_rows)),
        "accuracy": None,
        "per_class": None,
        "confusion_matrix": None,
    }
    if len(test_rows):
        predictions = model.predict(matrix[test_rows]).astype(np.int8)
        metrics.update(_binary_metrics(
            np.asarray(test_values, dtype=np.int8),
            predictions,
            labels=[0, 1],
            names=["inactive", "active"],
        ))
    return model, metrics


def _fit_body_shape_head(
    records: list[dict[str, Any]],
    matrix: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    random_seed: int,
    n_jobs: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    from lightgbm import LGBMClassifier

    train_rows, train_shapes = _target_rows(records, train_indices, "body_shape")
    train_rows = np.asarray([
        index for index, shapes in zip(train_rows, train_shapes, strict=True)
        if isinstance(shapes, list) and shapes
    ], dtype=np.int64)
    if not len(train_rows):
        return None, _skipped("no defined body-shape training targets")
    target_by_index = {
        int(index): records[int(index)]["targets"]["body_shape"]
        for index in train_rows
    }
    vocabulary = sorted({
        shape for shapes in target_by_index.values() for shape in shapes
    })
    classifiers = {}
    per_shape_metrics = {}
    skipped_shapes = {}
    for shape in vocabulary:
        labels = np.asarray([
            int(shape in target_by_index[int(index)]) for index in train_rows
        ], dtype=np.int8)
        if set(labels.tolist()) != {0, 1}:
            skipped_shapes[shape] = "training labels contain only one class"
            continue
        model = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.04,
            num_leaves=7,
            class_weight="balanced",
            random_state=random_seed,
            n_jobs=n_jobs,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
        model.fit(matrix[train_rows], labels)
        classifiers[shape] = model

        test_rows, test_shapes = _target_rows(records, test_indices, "body_shape")
        selected = [
            (int(index), shapes)
            for index, shapes in zip(test_rows, test_shapes, strict=True)
            if isinstance(shapes, list) and shapes
        ]
        if selected:
            test_x = matrix[[index for index, _ in selected]]
            test_y = np.asarray([int(shape in shapes) for _, shapes in selected], dtype=np.int8)
            predictions = model.predict(test_x).astype(np.int8)
            per_shape_metrics[shape] = _binary_metrics(
                test_y, predictions, labels=[0, 1], names=["absent", "present"]
            )
        else:
            per_shape_metrics[shape] = None

    if not classifiers:
        return None, {
            "status": "skipped",
            "reason": "no shape label has both positive and negative training examples",
            "train_count": int(len(train_rows)),
            "test_count": 0,
            "vocabulary": vocabulary,
            "skipped_shapes": skipped_shapes,
        }
    test_rows, test_shapes = _target_rows(records, test_indices, "body_shape")
    evaluated = [
        (int(index), shapes)
        for index, shapes in zip(test_rows, test_shapes, strict=True)
        if isinstance(shapes, list) and shapes
        and set(shapes).issubset(classifiers)
    ]
    exact_match_accuracy = None
    if evaluated:
        predictions = np.column_stack([
            classifiers[shape].predict(matrix[[index for index, _ in evaluated]]).astype(bool)
            for shape in classifiers
        ])
        truth = np.asarray([
            [shape in shapes for shape in classifiers] for _, shapes in evaluated
        ], dtype=bool)
        exact_match_accuracy = float(np.mean(np.all(predictions == truth, axis=1)))
    return {
        "vocabulary": vocabulary,
        "classifiers": classifiers,
    }, {
        "status": "trained",
        "train_count": int(len(train_rows)),
        "test_count": int(len(evaluated)),
        "vocabulary": vocabulary,
        "trained_shapes": sorted(classifiers),
        "skipped_shapes": skipped_shapes,
        "per_shape": per_shape_metrics,
        "exact_match_accuracy": exact_match_accuracy,
    }


def _fit_panel_count_head(
    records: list[dict[str, Any]],
    matrix: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    random_seed: int,
    n_jobs: int,
) -> tuple[Any | None, dict[str, Any]]:
    from lightgbm import LGBMClassifier

    indices, values = _target_rows(records, train_indices, "solar_panel_count")
    labels = np.asarray(values, dtype=np.int64)
    if len(indices) < 2 or len(np.unique(labels)) < 2:
        return None, _skipped("training targets need at least two distinct counts", len(indices))
    model = LGBMClassifier(
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=7,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(matrix[indices], labels)
    test_rows, test_values = _target_rows(records, test_indices, "solar_panel_count")
    metrics: dict[str, Any] = {
        "status": "trained",
        "train_count": int(len(indices)),
        "test_count": int(len(test_rows)),
        "accuracy": None,
        "mae": None,
        "rmse": None,
    }
    if len(test_rows):
        predictions = model.predict(matrix[test_rows]).astype(np.float64)
        errors = predictions - np.asarray(test_values, dtype=np.float64)
        metrics["accuracy"] = float(np.mean(predictions == np.asarray(test_values)))
        metrics["mae"] = float(np.mean(np.abs(errors)))
        metrics["rmse"] = float(np.sqrt(np.mean(np.square(errors))))
    return model, metrics


def fit_auxiliary_targets(
    records: list[dict[str, Any]],
    matrix: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    random_seed: int,
    n_jobs: int = 1,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Train defined synthetic-only targets on the shared grouped split."""
    models: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    target_manifest: dict[str, Any] = {}

    for target_name in REGRESSION_TARGETS:
        model, result = _fit_regression_head(
            records, matrix, train_indices, test_indices, target_name, random_seed, n_jobs
        )
        metrics[target_name] = result
        target_manifest[target_name] = {
            "definition": TARGET_DEFINITIONS[target_name],
            "source": "synthetic",
            "status": result["status"],
        }
        if model is not None:
            models[target_name] = model

    precession_model, precession_metrics = _fit_precession_head(
        records, matrix, train_indices, test_indices, random_seed, n_jobs
    )
    metrics["precession_active"] = precession_metrics
    target_manifest["precession_active"] = {
        "definition": TARGET_DEFINITIONS["precession_active"],
        "source": "synthetic",
        "status": precession_metrics["status"],
    }
    if precession_model is not None:
        models["precession_active"] = precession_model

    shape_model, shape_metrics = _fit_body_shape_head(
        records, matrix, train_indices, test_indices, random_seed, n_jobs
    )
    metrics["body_shape"] = shape_metrics
    target_manifest["body_shape"] = {
        "definition": TARGET_DEFINITIONS["body_shape"],
        "source": "synthetic",
        "status": shape_metrics["status"],
        "vocabulary": shape_metrics.get("vocabulary", []),
    }
    if shape_model is not None:
        models["body_shape"] = shape_model

    panel_model, panel_metrics = _fit_panel_count_head(
        records, matrix, train_indices, test_indices, random_seed, n_jobs
    )
    metrics["solar_panel_count"] = panel_metrics
    target_manifest["solar_panel_count"] = {
        "definition": TARGET_DEFINITIONS["solar_panel_count"],
        "source": "synthetic",
        "status": panel_metrics["status"],
    }
    if panel_model is not None:
        models["solar_panel_count"] = panel_model

    return models, metrics, target_manifest
