from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from satellite_lc_ml.db import (
    Base,
    LightcurveRow,
    SatelliteRow,
    build_database_url,
    database_connect_args,
    get_database_lightcurve,
    iter_database_lightcurves,
)
from satellite_lc_ml.cli import main


def test_build_database_url_encodes_credentials_and_ssl_mode():
    url = build_database_url({
        "PGHOST": "db.example.test",
        "PGPORT": "5433",
        "PGDATABASE": "satellites",
        "PGUSER": "reader",
        "PGPASSWORD": "p@ss/word",
        "PGSSLMODE": "require",
    })

    assert url.drivername == "postgresql+psycopg"
    assert url.host == "db.example.test"
    assert url.port == 5433
    assert url.password == "p@ss/word"
    assert url.query["sslmode"] == "require"


def test_build_database_url_requires_credentials():
    with pytest.raises(ValueError, match="PGHOST, PGDATABASE, PGUSER, PGPASSWORD"):
        build_database_url({})


def test_postgresql_connections_default_to_read_only():
    assert database_connect_args("postgresql+psycopg://reader@localhost/db") == {
        "options": "-c default_transaction_read_only=on"
    }
    assert database_connect_args("sqlite:///:memory:") == {}


def test_direct_mapping_reads_pickled_curve_and_satellite(tmp_path):
    database_path = tmp_path / "satellites.sqlite"
    engine = create_engine(f"sqlite:///{database_path}")
    Base.metadata.create_all(engine)
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with Session(engine) as session:
        satellite = SatelliteRow(id=7, norad="12345")
        curve = LightcurveRow(
            id=11,
            sat=satellite,
            ut_start=timestamp,
            ut_end=timestamp,
            dt=1.0,
            band="V",
            date_time=[timestamp],
            mag=[10.0],
            mag_err=None,
            site="test",
            stable_status=False,
            status_prob=100.0,
        )
        session.add(curve)
        session.commit()
    engine.dispose()

    rows = list(iter_database_lightcurves(f"sqlite:///{database_path}", batch_size=1))

    assert len(rows) == 1
    assert rows[0].id == 11
    assert rows[0].date_time == [timestamp]
    assert rows[0].stable_status is False
    assert rows[0].sat.norad == "12345"

    fetched = get_database_lightcurve(f"sqlite:///{database_path}", 11)

    assert fetched.id == 11
    assert fetched.sat.norad == "12345"
    with pytest.raises(ValueError, match="No light curve found with ID 12"):
        get_database_lightcurve(f"sqlite:///{database_path}", 12)


def test_export_db_does_not_connect_when_database_source_is_disabled(monkeypatch):
    monkeypatch.setenv("LC_DB", "false")
    monkeypatch.setenv("LC_SYNTH", "true")
    monkeypatch.setenv("LC_SYNTH_DIR", '["."]')

    with pytest.raises(ValueError, match="requires LC_DB=true"):
        main(["export-db", "--output", "curves.jsonl"])