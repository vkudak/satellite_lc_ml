"""Train and evaluate the initial Stable/Tumble LightGBM baseline."""

from __future__ import annotations

import json
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from .features import extract_features, extract_source_features
from .config import TrainingSourceConfig, load_training_source_config


STATE_CLASSES = ("Stable", "Rotating", "Rotating (Tumbling)")


def stratified_split_indices(
    labels: list[bool],
    test_size: float = 0.2,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split individual curves, preserving class proportions (not satellite groups)."""
    from sklearn.model_selection import train_test_split

    numeric_labels = np.asarray(labels, dtype=np.int8)
    class_counts = Counter(numeric_labels.tolist())
    if len(class_counts) != 2 or min(class_counts.values()) < 2:
        raise ValueError("At least two curves from each class are required for a stratified split")
    indices = np.arange(len(numeric_labels))
    return train_test_split(
        indices,
        test_size=test_size,
        random_state=random_seed,
        stratify=numeric_labels,
    )


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}") from exc
    return records


def _package_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def train_from_jsonl(
    input_path: str | Path,
    output_dir: str | Path,
    test_size: float = 0.2,
    random_seed: int = 42,
    n_jobs: int = 1,
) -> dict[str, Any]:
    from joblib import dump
    from lightgbm import LGBMClassifier
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        classification_report,
        confusion_matrix,
        roc_auc_score,
    )

    records = _read_jsonl(input_path)
    records = [
        record for record in records
        if record.get("status_prob") == 100
        and isinstance(record.get("stable_status"), bool)
    ]
    if not records:
        raise ValueError("No records with Boolean stable_status and status_prob == 100 were found")

    labels = [record["stable_status"] for record in records]
    train_indices, test_indices = stratified_split_indices(labels, test_size, random_seed)
    feature_rows = [extract_features(record) for record in records]
    feature_names = list(feature_rows[0])
    if any(list(features) != feature_names for features in feature_rows[1:]):
        raise ValueError("Feature names or ordering differ between curves")
    matrix = np.asarray([[features[name] for name in feature_names] for features in feature_rows])
    target = np.asarray(labels, dtype=np.int8)

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(matrix[train_indices], target[train_indices])
    test_labels = target[test_indices]
    probabilities = model.predict_proba(matrix[test_indices])[:, 1]
    predictions = (probabilities >= 0.5).astype(np.int8)

    metrics: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(test_labels, predictions)),
        "per_class": classification_report(
            test_labels,
            predictions,
            labels=[0, 1],
            target_names=["Tumble", "Stable"],
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix_labels_tumble_stable": confusion_matrix(
            test_labels, predictions, labels=[0, 1]
        ).tolist(),
        "class_counts": {
            "Tumble": int(np.count_nonzero(target == 0)),
            "Stable": int(np.count_nonzero(target == 1)),
        },
        "split_counts": {"train": int(len(train_indices)), "test": int(len(test_indices))},
    }
    if len(np.unique(test_labels)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(test_labels, probabilities))
        metrics["average_precision"] = float(average_precision_score(test_labels, probabilities))
        metrics["brier_score"] = float(brier_score_loss(test_labels, probabilities))

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    dump({"model": model, "feature_names": feature_names}, destination / "model.joblib")
    metrics["seed"] = random_seed
    metrics["test_size"] = test_size
    (destination / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "model": "LightGBM LGBMClassifier",
        "feature_names": feature_names,
        "input": Path(input_path).name,
        "split_unit": "individual lightcurve, stratified by stable_status",
        "versions": {
            package: _package_version(package)
            for package in ("satellite-lc-ml", "light-curve", "lightgbm", "numpy", "scikit-learn")
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metrics


def stratified_group_split_indices(
    labels: list[str],
    groups: list[str],
    test_size: float = 0.2,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split by source grouping keys while keeping all states in both partitions."""
    from sklearn.model_selection import StratifiedGroupKFold

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    if len(labels) != len(groups):
        raise ValueError("labels and groups must have the same length")
    if set(labels) != set(STATE_CLASSES):
        raise ValueError("Training requires at least one record from each state class")
    group_counts = {
        state: len({group for label, group in zip(labels, groups, strict=True) if label == state})
        for state in STATE_CLASSES
    }
    if min(group_counts.values()) < 2:
        raise ValueError(
            "At least two independent groups per state are required for grouped evaluation"
        )

    unique_groups = len(set(groups))
    split_count = min(unique_groups, max(2, round(1 / test_size)))
    target = np.asarray([STATE_CLASSES.index(label) for label in labels], dtype=np.int8)
    group_array = np.asarray(groups)
    candidates = []
    for attempt in range(32):
        splitter = StratifiedGroupKFold(
            n_splits=split_count,
            shuffle=True,
            random_state=random_seed + attempt,
        )
        for train_indices, test_indices in splitter.split(
            np.zeros(len(labels)), target, group_array
        ):
            if (
                set(target[train_indices]) == {0, 1, 2}
                and set(target[test_indices]) == {0, 1, 2}
            ):
                candidates.append((train_indices, test_indices))
        if candidates:
            break
    if not candidates:
        raise ValueError(
            "Could not create a grouped train/test split containing all three state classes"
        )
    return min(
        candidates,
        key=lambda split: abs(len(split[1]) / len(labels) - test_size),
    )


def _source_group(record: dict[str, Any], index: int) -> str:
    if record["source"] == "synthetic":
        group = record["group"]
        run = group.get("dataset_run_key")
        if run is None:
            run = group["seed"]
        return f"synthetic:{group['model']}:{run}"
    satellite_id = record.get("satellite_id")
    if satellite_id is not None:
        return f"postgresql:satellite:{satellite_id}"
    return f"postgresql:curve:{record.get('lightcurve_id', index)}"


def _load_source_records(source_config: TrainingSourceConfig) -> tuple[
    list[dict[str, Any]], dict[str, Any], list[dict[str, str]]
]:
    from .data import CurveExportError, curve_to_record

    if not isinstance(source_config, TrainingSourceConfig):
        raise TypeError("source_config must be a TrainingSourceConfig")

    records: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {
        "enabled": {
            "postgresql": source_config.database_enabled,
            "synthetic": source_config.synthetic_enabled,
        },
        "input_counts": {"postgresql": 0, "synthetic": 0},
        "exclusion_reasons": {"postgresql": {}, "synthetic": {}},
        "class_counts": {"postgresql": {}, "synthetic": {}},
    }
    rejections: list[dict[str, str]] = []

    if source_config.database_enabled:
        from .db import build_database_url, iter_database_lightcurves

        database_url = build_database_url()
        db_reasons: Counter[str] = Counter()
        for row in iter_database_lightcurves(database_url):
            source_stats["input_counts"]["postgresql"] += 1
            try:
                record = curve_to_record(row)
            except CurveExportError as exc:
                db_reasons[exc.reason] += 1
                rejections.append({
                    "source": "postgresql",
                    "record_id": str(getattr(row, "id", "")),
                    "reason": exc.reason,
                    "detail": str(exc),
                })
                continue
            record["source"] = "postgresql"
            record["state_label"] = "Stable" if record["stable_status"] else "Rotating"
            records.append(record)
        source_stats["exclusion_reasons"]["postgresql"] = dict(sorted(db_reasons.items()))

    if source_config.synthetic_enabled:
        from .synth import load_synthetic_records

        synthetic_result = load_synthetic_records(source_config.synthetic_dirs)
        source_stats["input_counts"]["synthetic"] = synthetic_result.files_seen
        source_stats["exclusion_reasons"]["synthetic"] = synthetic_result.exclusion_reasons
        for rejection in synthetic_result.rejections:
            rejections.append({
                "source": "synthetic",
                "record_id": rejection["file"],
                "reason": rejection["reason"],
                "detail": rejection["detail"],
            })
        records.extend(synthetic_result.records)
        source_stats["input_counts"]["synthetic_loaded"] = synthetic_result.files_loaded

    for source in ("postgresql", "synthetic"):
        counts = Counter(
            record["state_label"] for record in records if record["source"] == source
        )
        source_stats["class_counts"][source] = {
            state: counts.get(state, 0) for state in STATE_CLASSES
        }
    return records, source_stats, rejections


def train_from_sources(
    output_dir: str | Path,
    test_size: float = 0.2,
    random_seed: int = 42,
    source_config: TrainingSourceConfig | None = None,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Train the three-state classifier from enabled PostgreSQL/synthetic sources."""
    from joblib import dump
    from lightgbm import LGBMClassifier
    from sklearn.metrics import (
        balanced_accuracy_score,
        classification_report,
        confusion_matrix,
    )

    config = source_config or load_training_source_config()
    records, source_stats, rejections = _load_source_records(config)
    if not records:
        raise ValueError("No valid training records were loaded from enabled sources")

    labels = [record["state_label"] for record in records]
    groups = [_source_group(record, index) for index, record in enumerate(records)]
    train_indices, test_indices = stratified_group_split_indices(
        labels, groups, test_size, random_seed
    )
    feature_rows = [extract_source_features(record) for record in records]
    feature_names = list(feature_rows[0])
    if any(list(features) != feature_names for features in feature_rows[1:]):
        raise ValueError("Feature names or ordering differ between training records")
    matrix = np.asarray([[features[name] for name in feature_names] for features in feature_rows])
    target = np.asarray([STATE_CLASSES.index(label) for label in labels], dtype=np.int8)
    from .targets import fit_auxiliary_targets

    auxiliary_models, auxiliary_metrics, auxiliary_manifest = fit_auxiliary_targets(
        records,
        matrix,
        train_indices,
        test_indices,
        random_seed,
        n_jobs=n_jobs,
    )

    model = LGBMClassifier(
        objective="multiclass",
        num_class=len(STATE_CLASSES),
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=n_jobs,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    train_sources = [records[index]["source"] for index in train_indices]
    source_record_counts = Counter(train_sources)
    active_sources = len(source_record_counts)
    sample_weights = np.asarray([
        len(train_indices) / (active_sources * source_record_counts[source])
        for source in train_sources
    ])
    model.fit(matrix[train_indices], target[train_indices], sample_weight=sample_weights)
    test_labels = target[test_indices]
    probabilities = model.predict_proba(matrix[test_indices])
    predictions = model.classes_[np.argmax(probabilities, axis=1)]
    test_sources = np.asarray([records[index]["source"] for index in test_indices])

    metrics: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(test_labels, predictions)),
        "per_class": classification_report(
            test_labels,
            predictions,
            labels=[0, 1, 2],
            target_names=list(STATE_CLASSES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix_labels_stable_rotating_tumbling": confusion_matrix(
            test_labels, predictions, labels=[0, 1, 2]
        ).tolist(),
        "class_counts": {
            state: int(np.count_nonzero(target == index))
            for index, state in enumerate(STATE_CLASSES)
        },
        "split_counts": {
            "train": int(len(train_indices)),
            "test": int(len(test_indices)),
        },
        "test_class_counts": {
            state: int(np.count_nonzero(test_labels == index))
            for index, state in enumerate(STATE_CLASSES)
        },
        "per_source": {},
        "auxiliary_targets": auxiliary_metrics,
    }
    for source in ("postgresql", "synthetic"):
        source_mask = test_sources == source
        source_labels = test_labels[source_mask]
        source_predictions = predictions[source_mask]
        if not len(source_labels):
            metrics["per_source"][source] = {
                "test_count": 0,
                "balanced_accuracy": None,
                "per_class": None,
                "confusion_matrix": None,
            }
            continue
        source_confusion = confusion_matrix(source_labels, source_predictions, labels=[0, 1, 2])
        source_class_metrics = {}
        for index, state in enumerate(STATE_CLASSES):
            true_positive = int(source_confusion[index, index])
            support = int(np.sum(source_confusion[index, :]))
            predicted_count = int(np.sum(source_confusion[:, index]))
            precision = true_positive / predicted_count if predicted_count else 0.0
            recall = true_positive / support if support else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )
            source_class_metrics[state] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        metrics["per_source"][source] = {
            "test_count": int(len(source_labels)),
            "balanced_accuracy": float(np.mean([
                values["recall"]
                for values in source_class_metrics.values()
                if values["support"] > 0
            ])),
            "per_class": source_class_metrics,
            "confusion_matrix": source_confusion.tolist(),
        }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    dump({
        "model": model,
        "feature_names": feature_names,
        "class_names": list(STATE_CLASSES),
        "target_models": auxiliary_models,
    }, destination / "model.joblib")
    metrics["seed"] = random_seed
    metrics["test_size"] = test_size
    (destination / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    source_stats["class_counts"]["combined"] = {
        state: int(np.count_nonzero(target == index))
        for index, state in enumerate(STATE_CLASSES)
    }
    manifest = {
        "schema_version": 2,
        "model": "LightGBM LGBMClassifier",
        "target": "state",
        "classes": list(STATE_CLASSES),
        "target_definitions": {
            "Stable": "attitude.rotating=false and attitude.tumbling_active=false",
            "Rotating": "attitude.rotating=true and attitude.tumbling_active=false",
            "Rotating (Tumbling)": "attitude.tumbling_active=true",
            "postgresql": "stable_status=true maps to Stable; false maps to Rotating",
        },
        "feature_names": feature_names,
        "sources": source_stats,
        "synthetic_directories": [
            str(directory) for directory in config.synthetic_dirs
        ] if config.synthetic_enabled else [],
        "grouped_split": "synthetic model/run; PostgreSQL satellite where available",
        "source_weighting": (
            "Each enabled source contributes equal total sample weight in the training split"
        ),
        "auxiliary_targets": auxiliary_manifest,
        "versions": {
            package: _package_version(package)
            for package in ("satellite-lc-ml", "light-curve", "lightgbm", "numpy", "scikit-learn")
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (destination / "rejected.jsonl").write_text(
        "".join(json.dumps(rejection, allow_nan=False) + "\n" for rejection in rejections),
        encoding="utf-8",
    )
    return metrics