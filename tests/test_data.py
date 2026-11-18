from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from satellite_lc_ml.data import (
    CurveExportError,
    curve_to_record,
    database_curve_to_prediction_record,
    export_records,
)
from satellite_lc_ml.train import stratified_split_indices


def make_curve(curve_id=1, stable=True, confidence=100.0, count=12):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return SimpleNamespace(
        id=curve_id,
        sat_id=42,
        sat=SimpleNamespace(norad="12345"),
        date_time=[start + timedelta(seconds=index) for index in range(count)],
        mag=[10.0 + index / 10 for index in range(count)],
        mag_err=None,
        stable_status=stable,
        status_prob=confidence,
        band="V",
        site="test",
        ut_start=start,
        ut_end=start + timedelta(seconds=count - 1),
        dt=1.0,
    )


def test_curve_to_record_converts_time_and_preserves_false_label():
    record = curve_to_record(make_curve(stable=False))

    assert record["stable_status"] is False
    assert record["status_prob"] == 100
    assert record["time_seconds"] == list(range(12))
    assert record["mag_err"] is None
    assert record["norad"] == "12345"


def test_curve_to_record_accepts_numpy_datetime_array():
    curve = make_curve()
    curve.date_time = np.asarray(curve.date_time, dtype=object)

    record = curve_to_record(curve)

    assert record["time_seconds"] == list(range(12))


def test_curve_to_record_rejects_nat_timestamp():
    curve = make_curve()
    curve.date_time[3] = np.datetime64("NaT")

    with pytest.raises(CurveExportError) as error:
        curve_to_record(curve)

    assert error.value.reason == "invalid_time"


def test_curve_to_record_rejects_non_100_confidence():
    with pytest.raises(CurveExportError, match="status_prob == 100") as error:
        curve_to_record(make_curve(confidence=99.9))

    assert error.value.reason == "confidence_not_100"


def test_curve_to_record_rejects_mismatched_arrays():
    curve = make_curve()
    curve.mag = curve.mag[:-1]

    with pytest.raises(CurveExportError) as error:
        curve_to_record(curve)

    assert error.value.reason == "length_mismatch"


def test_database_prediction_record_does_not_require_labels_and_sorts_observations():
    curve = make_curve()
    curve.stable_status = None
    curve.status_prob = None
    curve.date_time.reverse()
    curve.mag.reverse()
    curve.mag_err = [0.05 + index / 100 for index in range(12)][::-1]

    record = database_curve_to_prediction_record(curve)

    assert record["source"] == "postgresql"
    assert record["lightcurve_id"] == 1
    assert record["time_seconds"] == list(range(12))
    assert record["mag"] == sorted(curve.mag)
    assert record["mag_err"] == sorted(curve.mag_err)
    assert record["geometry"] == {}


def test_export_writes_eligible_rows_and_rejection_report(tmp_path):
    output = tmp_path / "curves.jsonl"
    manifest = export_records(
        [make_curve(), make_curve(curve_id=2, stable=False, confidence=80)],
        output,
    )

    assert manifest["seen"] == 2
    assert manifest["exported"] == 1
    assert manifest["exclusion_reasons"] == {"confidence_not_100": 1}
    assert output.exists()
    assert (tmp_path / "curves.manifest.json").exists()
    assert '"lightcurve_id": 2' in (tmp_path / "curves.rejected.jsonl").read_text()


def test_stratified_split_is_per_curve_and_keeps_both_classes():
    labels = [True] * 10 + [False] * 10
    train_indices, test_indices = stratified_split_indices(labels, test_size=0.2, random_seed=7)

    assert set(labels[index] for index in train_indices) == {True, False}
    assert set(labels[index] for index in test_indices) == {True, False}
    assert set(train_indices).isdisjoint(test_indices)