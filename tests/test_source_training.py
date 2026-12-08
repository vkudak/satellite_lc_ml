import csv
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from joblib import load

from satellite_lc_ml.config import TrainingSourceConfig, load_lgbm_n_jobs
from satellite_lc_ml import cli
from satellite_lc_ml.features import extract_source_features
from satellite_lc_ml.inference import predict_record, predict_synthetic_csv
from satellite_lc_ml.synth import load_synthetic_records
from satellite_lc_ml.train import (
    _source_group,
    stratified_group_split_indices,
    train_from_sources,
)


CSV_COLUMNS = [
    "time_from_start_s",
    "range_m",
    "azimuth_deg",
    "elevation_deg",
    "phase_angle_deg",
    "visible",
    "eclipsed",
    "shadow_state",
    "solar_illumination_fraction",
    "render_flux_linear_rgb",
    "flux_with_range_correction",
    "relative_flux",
    "relative_flux_noisy",
    "noise_sigma",
]


def _write_synthetic_curve(directory, curve_index, state):
    directory.mkdir(parents=True, exist_ok=True)
    run_index = curve_index // 4
    if state == "Stable":
        attitude = {"rotating": False, "tumbling_active": False}
    elif state == "Rotating (Tumbling)":
        attitude = {"rotating": True, "tumbling_active": True}
    else:
        precession_active = curve_index % 4 == 2
        attitude = {
            "rotating": True,
            "tumbling_active": False,
            "spin_period_s": 10.0 + run_index * 2,
            "precession_active": precession_active,
        }
        if precession_active:
            attitude["precession_angle_deg"] = 15.0 + run_index
            attitude["precession_period_s"] = 45.0 + run_index * 5
    metadata = {
        "model": "/models/Lotos_model.blend",
        "curve_index": curve_index,
        "seed": run_index,
        "dataset_run_key": f"run-{run_index}",
        "attitude": attitude,
        "render": {
            "body_shape": ["cylinder" if run_index % 2 == 0 else "cube"],
            "solar_panel_count": run_index % 3,
        },
    }
    stem = f"curve-{curve_index}"
    (directory / f"{stem}.json").write_text(json.dumps(metadata), encoding="utf-8")
    rows = []
    for sample in range(20):
        value = 1.0 - 0.01 * sample
        rows.append({
            "time_from_start_s": sample * 5,
            "range_m": 800_000 + sample,
            "azimuth_deg": sample,
            "elevation_deg": 25 + sample / 2,
            "phase_angle_deg": 60,
            "visible": 1,
            "eclipsed": 0,
            "shadow_state": "sunlit",
            "solar_illumination_fraction": 1,
            "render_flux_linear_rgb": 10 * value,
            "flux_with_range_correction": 9 * value,
            "relative_flux": value,
            "relative_flux_noisy": value,
            "noise_sigma": 0.01,
        })
    with (directory / f"{stem}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _database_curve(curve_id, stable):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    times = [start + timedelta(seconds=index * 5) for index in range(20)]
    return SimpleNamespace(
        id=curve_id,
        sat_id=curve_id,
        sat=SimpleNamespace(id=curve_id, norad=str(curve_id)),
        date_time=times,
        mag=(12 + 0.1 * np.sin(np.arange(20) / 3)).tolist(),
        mag_err=[0.05] * 20,
        stable_status=stable,
        status_prob=100.0,
        band="V",
        site="test",
        ut_start=times[0],
        ut_end=times[-1],
        dt=5.0,
    )


def test_source_feature_extraction_does_not_use_target_metadata(tmp_path):
    _write_synthetic_curve(tmp_path, 1, "Rotating")
    from satellite_lc_ml.synth import load_synthetic_records

    record = load_synthetic_records([tmp_path]).records[0]
    original_features = extract_source_features(record)
    record["targets"]["spin_period_s"] = 9000
    record["targets"]["body_shape"] = ["changed"]

    assert extract_source_features(record) == original_features


def test_missing_database_magnitude_errors_use_default_005_mag():
    record = {
        "source": "postgresql",
        "time_seconds": (np.arange(20) * 0.5).tolist(),
        "mag": (12 + 0.2 * np.sin(np.arange(20) / 3)).tolist(),
        "geometry": {},
    }

    missing_error_features = extract_source_features(record)
    default_error_features = extract_source_features({
        **record,
        "mag_err": [0.05] * len(record["mag"]),
    })

    assert missing_error_features["measurement_errors_available"] == 0.0
    assert default_error_features["measurement_errors_available"] == 1.0
    for name in missing_error_features.keys() - {"measurement_errors_available"}:
        assert missing_error_features[name] == pytest.approx(default_error_features[name])


def test_train_cli_uses_env_source_settings_when_input_is_omitted(tmp_path, monkeypatch, capsys):
    synthetic_dir = tmp_path / "synthetic"
    synthetic_dir.mkdir()
    env_file = tmp_path / ".env"
    env_file.write_text(
        f'LC_DB=false\nLC_SYNTH=true\nLC_SYNTH_DIR=["{synthetic_dir}"]\nLC_LGBM_N_JOBS=4\n',
        encoding="utf-8",
    )
    for name in ("LC_DB", "LC_SYNTH", "LC_SYNTH_DIR", "LC_LGBM_N_JOBS"):
        monkeypatch.delenv(name, raising=False)
    captured = {}

    def fake_train(output_dir, test_size, random_seed, source_config, n_jobs):
        captured["config"] = source_config
        captured["n_jobs"] = n_jobs
        return {"trained": True}

    monkeypatch.setattr(cli, "train_from_sources", fake_train)

    result = cli.main([
        "train",
        "--output",
        str(tmp_path / "artifact"),
        "--env-file",
        str(env_file),
    ])

    assert result == 0
    assert captured["config"].database_enabled is False
    assert captured["config"].synthetic_enabled is True
    assert captured["config"].synthetic_dirs == (synthetic_dir,)
    assert captured["n_jobs"] == 4
    assert json.loads(capsys.readouterr().out) == {"trained": True}


def test_predict_cli_loads_postgresql_curve_from_env_file(tmp_path, monkeypatch, capsys):
    env_file = tmp_path / ".env"
    env_file.write_text("PGHOST=db.example.test\n", encoding="utf-8")
    curve = _database_curve(321, stable=True)
    captured = {}
    monkeypatch.setattr(cli, "load_model_artifact", lambda path: {"model": "artifact"})
    monkeypatch.setattr(cli, "build_database_url", lambda: "postgresql://test")
    monkeypatch.setattr(
        cli,
        "get_database_lightcurve",
        lambda database_url, lightcurve_id: captured.update(
            database_url=database_url,
            lightcurve_id=lightcurve_id,
        ) or curve,
    )
    monkeypatch.setattr(
        cli,
        "database_curve_to_prediction_record",
        lambda row: {"source": "postgresql", "lightcurve_id": row.id},
    )
    monkeypatch.setattr(
        cli,
        "predict_record",
        lambda record, artifact: {
            "predicted_state": "Stable",
            "source": record["source"],
            "lightcurve_id": record["lightcurve_id"],
        },
    )

    assert cli.main([
        "predict",
        "--model",
        str(tmp_path / "model.joblib"),
        "--input",
        "pg_lc_id=321",
        "--env-file",
        str(env_file),
    ]) == 0

    assert captured == {"database_url": "postgresql://test", "lightcurve_id": 321}
    assert json.loads(capsys.readouterr().out) == {
        "predicted_state": "Stable",
        "source": "postgresql",
        "lightcurve_id": 321,
    }


def test_load_lgbm_n_jobs_defaults_to_one_and_validates_values():
    assert load_lgbm_n_jobs({}) == 1
    assert load_lgbm_n_jobs({"LC_LGBM_N_JOBS": "4"}) == 4
    assert load_lgbm_n_jobs({"LC_LGBM_N_JOBS": "-1"}) == -1
    for value in ("0", "-2", "many"):
        with pytest.raises(ValueError, match="LC_LGBM_N_JOBS"):
            load_lgbm_n_jobs({"LC_LGBM_N_JOBS": value})


def test_synthetic_only_training_writes_three_class_artifacts(tmp_path, capsys):
    states = ("Stable", "Rotating", "Rotating", "Rotating (Tumbling)")
    for curve_index in range(16):
        _write_synthetic_curve(
            tmp_path / "synthetic",
            curve_index,
            states[curve_index % len(states)],
        )
    loaded_records = load_synthetic_records([tmp_path / "synthetic"]).records
    labels = [record["state_label"] for record in loaded_records]
    groups = [
        _source_group(record, index)
        for index, record in enumerate(loaded_records)
    ]
    train_indices, test_indices = stratified_group_split_indices(
        labels, groups, test_size=0.25, random_seed=7
    )
    assert {groups[index] for index in train_indices}.isdisjoint(
        groups[index] for index in test_indices
    )

    output_dir = tmp_path / "artifact"
    metrics = train_from_sources(
        output_dir,
        test_size=0.25,
        random_seed=7,
        source_config=TrainingSourceConfig(
            database_enabled=False,
            synthetic_enabled=True,
            synthetic_dirs=(tmp_path / "synthetic",),
        ),
    )

    assert set(metrics["class_counts"]) == {"Stable", "Rotating", "Rotating (Tumbling)"}
    assert metrics["split_counts"]["train"] + metrics["split_counts"]["test"] == 16
    assert all(metrics["test_class_counts"][state] > 0 for state in states)
    assert (output_dir / "model.joblib").is_file()
    assert (output_dir / "manifest.json").is_file()
    assert (output_dir / "metrics.json").is_file()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["enabled"] == {"postgresql": False, "synthetic": True}
    assert manifest["sources"]["input_counts"]["synthetic"] == 16
    artifact = load(output_dir / "model.joblib")
    assert set(artifact["target_models"]) == {
        "spin_period_s",
        "precession_active",
        "precession_angle_deg",
        "precession_period_s",
        "body_shape",
        "solar_panel_count",
    }
    assert set(metrics["auxiliary_targets"]) == set(artifact["target_models"])
    assert metrics["auxiliary_targets"]["spin_period_s"]["train_count"] == 6
    assert metrics["auxiliary_targets"]["spin_period_s"]["test_count"] == 2
    assert metrics["auxiliary_targets"]["precession_angle_deg"]["train_count"] == 3
    assert metrics["auxiliary_targets"]["precession_angle_deg"]["test_count"] == 1
    assert manifest["auxiliary_targets"]["body_shape"]["source"] == "synthetic"
    sample_features = extract_source_features(loaded_records[0])
    sample_matrix = np.asarray([[
        sample_features[name] for name in artifact["feature_names"]
    ]])
    assert artifact["target_models"]["spin_period_s"].predict(sample_matrix).shape == (1,)
    assert artifact["target_models"]["precession_active"].predict_proba(sample_matrix).shape == (1, 2)
    assert artifact["target_models"]["solar_panel_count"].predict(sample_matrix).shape == (1,)
    assert all(
        classifier.predict(sample_matrix).shape == (1,)
        for classifier in artifact["target_models"]["body_shape"]["classifiers"].values()
    )
    prediction = predict_synthetic_csv(
        tmp_path / "synthetic" / "curve-0.csv",
        artifact,
    )
    assert prediction["predicted_state"] in states[:3]
    assert set(prediction["state_probabilities_percent"]) == {
        "Stable",
        "Rotating",
        "Rotating (Tumbling)",
    }
    assert sum(prediction["state_probabilities_percent"].values()) == pytest.approx(100.0)
    assert "not been calibrated" in prediction["probability_note"]
    assert cli.main([
        "predict",
        "--model",
        str(output_dir / "model.joblib"),
        "--input",
        str(tmp_path / "synthetic" / "curve-0.csv"),
    ]) == 0
    cli_prediction = json.loads(capsys.readouterr().out)
    assert cli_prediction["predicted_state"] in states[:3]


def test_combined_training_reads_postgresql_only_when_enabled(tmp_path, monkeypatch):
    states = ("Stable", "Rotating", "Rotating", "Rotating (Tumbling)")
    synthetic_dir = tmp_path / "synthetic"
    for curve_index in range(16):
        _write_synthetic_curve(
            synthetic_dir,
            curve_index,
            states[curve_index % len(states)],
        )
    database_rows = [
        _database_curve(curve_id, stable=(curve_id % 2 == 0))
        for curve_id in range(20, 28)
    ]
    monkeypatch.setattr("satellite_lc_ml.db.build_database_url", lambda: "postgresql://test")
    monkeypatch.setattr(
        "satellite_lc_ml.db.iter_database_lightcurves",
        lambda database_url: iter(database_rows),
    )

    output_dir = tmp_path / "combined-artifact"
    train_from_sources(
        output_dir,
        test_size=0.25,
        random_seed=7,
        source_config=TrainingSourceConfig(
            database_enabled=True,
            synthetic_enabled=True,
            synthetic_dirs=(synthetic_dir,),
        ),
    )

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["input_counts"]["postgresql"] == 8
    assert manifest["sources"]["class_counts"]["postgresql"] == {
        "Stable": 4,
        "Rotating": 4,
        "Rotating (Tumbling)": 0,
    }
    db_curve = _database_curve(99, stable=True)
    record = {
        "source": "postgresql",
        "time_seconds": list(range(0, 100, 5)),
        "mag": db_curve.mag,
        "mag_err": db_curve.mag_err,
        "geometry": {},
    }
    prediction = predict_record(record, load(output_dir / "model.joblib"))
    assert prediction["predicted_state"] in states[:3]
    assert sum(prediction["state_probabilities_percent"].values()) == pytest.approx(100.0)
