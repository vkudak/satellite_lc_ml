import json

import pytest

from satellite_lc_ml.config import load_training_source_config


def test_source_config_parses_enabled_sources_and_multiple_synthetic_dirs(tmp_path):
    first_dir = tmp_path / "synthetic-a"
    second_dir = tmp_path / "synthetic-b"
    first_dir.mkdir()
    second_dir.mkdir()

    config = load_training_source_config({
        "LC_DB": "false",
        "LC_SYNTH": "true",
        "LC_SYNTH_DIR": json.dumps([str(first_dir), str(second_dir)]),
    })

    assert config.database_enabled is False
    assert config.synthetic_enabled is True
    assert config.synthetic_dirs == (first_dir, second_dir)


def test_source_config_defaults_database_to_disabled(tmp_path):
    synthetic_dir = tmp_path / "synthetic"
    synthetic_dir.mkdir()

    config = load_training_source_config({
        "LC_SYNTH": "true",
        "LC_SYNTH_DIR": json.dumps([str(synthetic_dir)]),
    })

    assert config.database_enabled is False
    assert config.synthetic_enabled is True


def test_source_config_requires_explicit_source_when_settings_are_missing():
    with pytest.raises(ValueError, match="At least one training source"):
        load_training_source_config({})


@pytest.mark.parametrize("value", ["yes", "1", "enabled", ""])
def test_source_config_rejects_unrecognized_boolean_values(value):
    with pytest.raises(ValueError, match="LC_DB must be 'true' or 'false'"):
        load_training_source_config({"LC_DB": value, "LC_SYNTH": "true"})


def test_source_config_requires_at_least_one_enabled_source():
    with pytest.raises(ValueError, match="At least one training source"):
        load_training_source_config({"LC_DB": "false", "LC_SYNTH": "false"})


def test_source_config_requires_synthetic_data_when_database_is_enabled():
    with pytest.raises(ValueError, match="LC_DB=true requires LC_SYNTH=true"):
        load_training_source_config({"LC_DB": "true", "LC_SYNTH": "false"})


@pytest.mark.parametrize("value", ["not-json", "{}", '["", 1]'])
def test_source_config_rejects_invalid_synthetic_directory_lists(value):
    with pytest.raises(ValueError, match="LC_SYNTH_DIR must be"):
        load_training_source_config({
            "LC_DB": "false",
            "LC_SYNTH": "true",
            "LC_SYNTH_DIR": value,
        })


def test_source_config_requires_directories_when_synthetic_source_enabled():
    with pytest.raises(ValueError, match="at least one directory"):
        load_training_source_config({"LC_DB": "false", "LC_SYNTH": "true"})


def test_source_config_rejects_nonexistent_synthetic_directory(tmp_path):
    missing_dir = tmp_path / "missing"

    with pytest.raises(ValueError, match="not directories"):
        load_training_source_config({
            "LC_DB": "false",
            "LC_SYNTH": "true",
            "LC_SYNTH_DIR": json.dumps([str(missing_dir)]),
        })
