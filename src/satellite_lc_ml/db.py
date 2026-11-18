"""Read-only SQLAlchemy mapping for the existing PostgreSQL schema."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, URL, create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, joinedload, mapped_column, relationship
from sqlalchemy.types import PickleType


class Base(DeclarativeBase):
    pass


class SatelliteRow(Base):
    __tablename__ = "satellite"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    norad: Mapped[str] = mapped_column(String(15), nullable=False)


class LightcurveRow(Base):
    __tablename__ = "lightcurve"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sat_id: Mapped[int | None] = mapped_column(ForeignKey("satellite.id"), nullable=True)
    ut_start: Mapped[Any] = mapped_column(DateTime, nullable=False)
    ut_end: Mapped[Any] = mapped_column(DateTime, nullable=False)
    dt: Mapped[float] = mapped_column(Float, nullable=False)
    band: Mapped[str] = mapped_column(String(5), nullable=False)
    date_time: Mapped[Any] = mapped_column(PickleType, nullable=False)
    mag: Mapped[Any] = mapped_column(PickleType, nullable=False)
    mag_err: Mapped[Any | None] = mapped_column(PickleType, nullable=True)
    site: Mapped[str | None] = mapped_column(String(50), nullable=True)
    stable_status: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    status_prob: Mapped[float | None] = mapped_column(Float, nullable=True)
    sat: Mapped[SatelliteRow | None] = relationship()


def build_database_url(environ: Mapping[str, str] | None = None) -> URL:
    """Build a PostgreSQL URL without requiring credentials in source code."""
    values = os.environ if environ is None else environ
    required = ("PGHOST", "PGDATABASE", "PGUSER", "PGPASSWORD")
    missing = [key for key in required if not values.get(key)]
    if missing:
        raise ValueError("Missing database settings in environment: " + ", ".join(missing))

    query = {}
    if values.get("PGSSLMODE"):
        query["sslmode"] = values["PGSSLMODE"]
    return URL.create(
        drivername="postgresql+psycopg",
        username=values["PGUSER"],
        password=values["PGPASSWORD"],
        host=values["PGHOST"],
        port=int(values.get("PGPORT", "5432")),
        database=values["PGDATABASE"],
        query=query,
    )


def database_connect_args(database_url: str | URL) -> dict[str, str]:
    """Set PostgreSQL connections to read-only by default."""
    if make_url(database_url).get_backend_name() == "postgresql":
        return {"options": "-c default_transaction_read_only=on"}
    return {}


def iter_database_lightcurves(database_url: str | URL, batch_size: int = 500) -> Iterator[Any]:
    """Yield mapped rows in batches without permitting database writes."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=database_connect_args(database_url),
    )
    statement = (
        select(LightcurveRow)
        .options(joinedload(LightcurveRow.sat))
        .order_by(LightcurveRow.id)
        .execution_options(yield_per=batch_size)
    )
    try:
        with Session(engine, autoflush=False, expire_on_commit=False) as session, session.begin():
            if engine.dialect.name == "postgresql":
                session.execute(text("SET TRANSACTION READ ONLY"))
            yield from session.scalars(statement)
    finally:
        engine.dispose()


def get_database_lightcurve(database_url: str | URL, lightcurve_id: int) -> LightcurveRow:
    """Fetch one light curve by ID without permitting database writes."""
    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        connect_args=database_connect_args(database_url),
    )
    try:
        with Session(engine, autoflush=False, expire_on_commit=False) as session, session.begin():
            if engine.dialect.name == "postgresql":
                session.execute(text("SET TRANSACTION READ ONLY"))
            lightcurve = session.scalar(
                select(LightcurveRow)
                .options(joinedload(LightcurveRow.sat))
                .where(LightcurveRow.id == lightcurve_id)
            )
            if lightcurve is None:
                raise ValueError(f"No light curve found with ID {lightcurve_id}")
            return lightcurve
    finally:
        engine.dispose()