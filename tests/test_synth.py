import csv
import json

import pytest

from satellite_lc_ml.synth import load_synthetic_records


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


def write_synthetic_pair(directory, stem, *, attitude=None, rows=None, metadata=None):
    directory.mkdir(parents=True, exist_ok=True)
    curve_metadata = metadata or {
        "model": "/models/Lotos_model.blend",
        "curve_index": 3,
        "seed": 42,
        "dataset_run_key": "run-a",
        "attitude": attitude or {
            "rotating": True,
            "tumbling_active": False,
            "spin_period_s": 12.5,
            "precession_active": True,
            "precession_angle_deg": 20.0,
            "precession_period_s": 55.0,
        },
        "render": {"body_shape": ["cylinder"], "solar_panel_count": 2},
    }
    (directory / f"{stem}.json").write_text(json.dumps(curve_metadata), encoding="utf-8")
    sample_rows = rows or [
        {
            "time_from_start_s": index * 5,
            "range_m": 800_000 + index,
            "azimuth_deg": index,
            "elevation_deg": 20 + index,
            "phase_angle_deg": 60,
            "visible": 1,
            "eclipsed": 0,
            "shadow_state": "sunlit",
            "solar_illumination_fraction": 1,
            "render_flux_linear_rgb": 10,
            "flux_with_range_correction": 9,
            "relative_flux": 1 - index * 0.01,
            "relative_flux_noisy": 1 - index * 0.01,
            "noise_sigma": 0.01,
        }
        for index in range(12)
    ]
    with (directory / f"{stem}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(sample_rows)


def test_loader_reads_multiple_directories_and_preserves_signal_context(tmp_path):
    first_dir = tmp_path / "set-a"
    second_dir = tmp_path / "set-b"
    write_synthetic_pair(first_dir, "curve-a")
    write_synthetic_pair(second_dir, "curve-b")

    result = load_synthetic_records([first_dir, second_dir])

    assert result.files_seen == result.files_loaded == 2
    assert not result.rejections
    record = result.records[0]
    assert record["state_label"] == "Rotating"
    assert record["time_seconds"] == list(range(0, 60, 5))
    assert record["flux"]["relative_flux_noisy"][0] == 1
    assert record["geometry"]["phase_angle_deg"] == [60] * 12
    assert record["targets"] == {
        "spin_period_s": 12.5,
        "precession_active": True,
        "precession_angle_deg": 20.0,
        "precession_period_s": 55.0,
        "body_shape": ["cylinder"],
        "solar_panel_count": 2,
    }
    assert record["group"] == {
        "model": "Lotos_model",
        "dataset_run_key": "run-a",
        "seed": 42,
    }


@pytest.mark.parametrize(
    ("attitude", "expected_state"),
    [
        (
            {"rotating": False, "tumbling_active": False},
            "Stable",
        ),
        (
            {"rotating": True, "tumbling_active": True},
            "Rotating (Tumbling)",
        ),
    ],
)
def test_state_mapping_masks_inapplicable_parameter_targets(
    tmp_path, attitude, expected_state
):
    directory = tmp_path / "data"
    write_synthetic_pair(directory, "curve", attitude=attitude)

    record = load_synthetic_records([directory]).records[0]

    assert record["state_label"] == expected_state
    assert record["targets"]["spin_period_s"] is None
    assert record["targets"]["precession_active"] is None
    assert record["targets"]["precession_angle_deg"] is None
    assert record["targets"]["precession_period_s"] is None


def test_loader_reports_missing_sidecars_and_malformed_curves(tmp_path):
    directory = tmp_path / "data"
    directory.mkdir()
    (directory / "missing-sidecar.csv").write_text("not a curve", encoding="utf-8")
    (directory / "bad-columns.json").write_text(
        json.dumps({
            "model": "/models/Lotos_model.blend",
            "curve_index": 1,
            "seed": 1,
            "attitude": {"rotating": False, "tumbling_active": False},
            "render": {},
        }),
        encoding="utf-8",
    )
    (directory / "bad-columns.csv").write_text(
        "time_from_start_s,relative_flux_noisy\n1,1\n",
        encoding="utf-8",
    )

    result = load_synthetic_records([directory])

    assert result.files_seen == 2
    assert result.files_loaded == 0
    assert result.exclusion_reasons == {
        "missing_csv_columns": 1,
        "missing_sidecar": 1,
    }
    assert all(rejection["detail"] for rejection in result.rejections)


def test_loader_rejects_non_monotonic_time(tmp_path):
    directory = tmp_path / "data"
    rows = [
        {
            "time_from_start_s": 0 if index != 2 else 5,
            "range_m": 800_000,
            "azimuth_deg": 0,
            "elevation_deg": 20,
            "phase_angle_deg": 60,
            "visible": 1,
            "eclipsed": 0,
            "shadow_state": "sunlit",
            "solar_illumination_fraction": 1,
            "render_flux_linear_rgb": 10,
            "flux_with_range_correction": 9,
            "relative_flux": 1,
            "relative_flux_noisy": 1,
            "noise_sigma": 0.01,
        }
        for index in range(12)
    ]
    write_synthetic_pair(directory, "bad-time", rows=rows)

    result = load_synthetic_records([directory])

    assert result.files_loaded == 0
    assert result.exclusion_reasons == {"invalid_time": 1}


def test_loader_fails_when_directories_contain_no_csv_files(tmp_path):
    with pytest.raises(ValueError, match="No synthetic CSV files"):
        load_synthetic_records([tmp_path])
