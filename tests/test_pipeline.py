import json

import numpy as np

from satellite_lc_ml.features import extract_features
from satellite_lc_ml.train import train_from_jsonl


def make_record(curve_id, stable):
    times = np.linspace(0, 120, 60)
    rng = np.random.default_rng(curve_id)
    if stable:
        magnitudes = 12.0 + 0.2 * np.sin(2 * np.pi * times / 15 + curve_id) + rng.normal(0, 0.01, len(times))
    else:
        magnitudes = 12.0 + 0.015 * times + rng.normal(0, 0.03, len(times))
    return {
        "schema_version": 1,
        "lightcurve_id": curve_id,
        "satellite_id": curve_id % 3,
        "time_seconds": times.tolist(),
        "mag": magnitudes.tolist(),
        "mag_err": [0.05] * len(times),
        "stable_status": stable,
        "status_prob": 100.0,
    }


def test_light_curve_features_are_finite_and_named():
    features = extract_features(make_record(1, True))

    assert "light_curve_amplitude" in features
    assert features["n_observations"] == 60
    assert all(np.isfinite(value) for value in features.values())


def test_training_writes_loadable_artifact_and_metrics(tmp_path):
    from joblib import load

    input_path = tmp_path / "curves.jsonl"
    records = [make_record(index, stable=index % 2 == 0) for index in range(24)]
    input_path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

    output_dir = tmp_path / "artifact"
    metrics = train_from_jsonl(input_path, output_dir, test_size=0.25, random_seed=11)

    assert metrics["split_counts"] == {"train": 18, "test": 6}
    assert (output_dir / "model.joblib").is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "metrics.json").is_file()

    artifact = load(output_dir / "model.joblib")
    assert artifact["model"].predict_proba(
        np.asarray([[extract_features(records[0])[name] for name in artifact["feature_names"]]])
    ).shape == (1, 2)