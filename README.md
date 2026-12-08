# Satellite Lightcurve ML

Standalone export and training core for classifying satellite light curves as
Stable, Rotating, or Rotating (Tumbling). It retains the original binary
Stable/Tumble snapshot workflow and adds a source-aware three-state model.
Both use supervised LightGBM on numerical features from the
[`light-curve`](https://github.com/light-curve/light-curve-python) package; it
does not use a generative LLM (like ChatGPT or similar).

## Documentation

- [INSTALL](./docs/INSTALL.md): environment setup and source configuration.
- [TRAINING](./docs/TRAINING.md): training modes, labels, splits, and target
  heads.
- [OUTPUT](./docs/OUTPUT.md): model artifacts, reports, and prediction output.
- [INFERENCE](./docs/INFERENCE.md): CLI and Python examples for analyzing a
  light curve.

## Data contract

Each training example is one `Lightcurve`. Only rows with a non-null
`stable_status` and `status_prob == 100` are exported. `status_prob` means
confidence in the assigned class (whether Stable or Tumble), on a percentage
scale from 0 to 100. It is not `P(Stable)`.

Rows with lower or missing confidence are excluded and reported. Curves with
invalid or mismatched arrays, fewer than 10 samples, non-finite values, or
invalid supplied magnitude errors are recorded in a rejected-rows sidecar.
Times are converted to seconds relative to the first observation. Missing
`mag_err` is retained as null in the export. Source-aware feature extraction
assumes a default uncertainty of 0.05 mag when errors are missing and records
that they were unavailable. The legacy feature extractor continues to use
neutral unit errors for missing uncertainties.

The export is a versioned JSONL snapshot. Keep this snapshot before any future
whole-database scoring run changes `stable_status` or `status_prob`; do not
silently promote model predictions into verified training labels.

## Install

Run these commands from this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

Copy `.env.example` to `.env` and fill in the PostgreSQL settings. `.env` is
ignored by Git. When `LC_DB=true`, set `PGHOST`, `PGDATABASE`, `PGUSER`, and
`PGPASSWORD`; `PGPORT` defaults to `5432`, and `PGSSLMODE` is optional. The
database columns `stable_status` and `status_prob` must be added before export;
changing `models.py` alone does not alter an existing database. Synthetic-only
training does not require PostgreSQL credentials.

Source selection uses `LC_DB` and `LC_SYNTH`, each set to `true` or `false`.
PostgreSQL defaults to disabled (`LC_DB=false`) and is included only when
explicitly enabled. At least one source must be enabled. `export-db` requires
`LC_DB=true`; set it in `.env` before exporting. The example configuration
selects synthetic-only training. For training, setting `LC_DB=true` also
requires `LC_SYNTH=true`, because PostgreSQL curves are an optional supplement,
not a standalone training source. When enabling
synthetic data, set `LC_SYNTH_DIR` to a JSON array of existing directory paths,
for example `["data/synth-a","data/synth-b"]`. The synthetic loader validates
each CSV/JSON sidecar pair and returns per-curve state labels, conditional
targets, signal arrays, geometry, and rejection reasons. Source-based training
combines the synthetic loader with PostgreSQL only when `LC_DB=true`.
`LC_LGBM_N_JOBS` controls the number of LightGBM worker threads during
training; it defaults to `1`, and `-1` uses all available threads.

Use a dedicated PostgreSQL login that has `SELECT` permission only on the
required tables. Do not put an owner, superuser, or application-writer account
in `.env`. The exporter also disables ORM autoflush, sets PostgreSQL connections
read-only by default, and marks each export transaction `READ ONLY`.

## Export from PostgreSQL

Run from this project directory, or pass an alternate env file explicitly:

```bash
satellite-lc export-db \
  --output data/labeled_curves.jsonl
```

The command connects directly using SQLAlchemy and the `psycopg` PostgreSQL
driver. It uses a minimal mapping for the existing `satellite` and `lightcurve`
tables, reads PickleType values, and opens a read-only transaction. It issues
only `SELECT` and transaction read-only setup statements; it contains no schema
creation or data modification operations. It does not need Flask or import the
main application's modules. It creates:

- `labeled_curves.jsonl`: one portable record per eligible curve;
- `labeled_curves.manifest.json`: schema version and export/exclusion counts;
- `labeled_curves.rejected.jsonl`: IDs and reasons for excluded or invalid rows.

For a differently located env file:

```bash
satellite-lc export-db \
  --env-file /path/to/database.env \
  --output data/labeled_curves.jsonl
```

The database must be trusted: SQLAlchemy's `PickleType` deserializes Python
objects from database values. Do not use this adapter with an untrusted or
user-writable database.

## Train

```bash
satellite-lc train \
  --output artifacts/stable-tumble-v1
```

Without `--input`, `train` reads source selection from `.env`. PostgreSQL
requires the read-only database settings described above. For synthetic-only
training, set:

```env
LC_DB=false
LC_SYNTH=true
LC_SYNTH_DIR=["data/synth-a","data/synth-b"]
```

The source-based model predicts `Stable`, `Rotating`, or `Rotating (Tumbling)`.
PostgreSQL labels map `stable_status=true` to `Stable` and `false` to
`Rotating`; PostgreSQL records are never labeled as tumbling. Synthetic
spin/precession and object-property metadata are kept separate from input
features. The split groups synthetic curves by model/run and PostgreSQL curves
by satellite where available. `manifest.json` records sources, per-source
counts, exclusions, target definitions, and feature names; `rejected.jsonl`
contains excluded records and reasons.

Synthetic records also train conditional heads for spin period, precession
activity, and active-precession angle/period. Optional heads predict body shape
as multi-label categories (the training vocabulary is recorded in the
manifest) and solar-panel count as a discrete value. These heads use synthetic
records only and only where each target is defined. Reports include MAE/RMSE
for numeric targets; they do not claim a target is recoverable within an
unvalidated tolerance. The heads are stored under `target_models` in
`model.joblib`, with target-specific metrics in `metrics.json`.

To keep using the original binary model from an exported JSONL snapshot, pass
`--input`:

```bash
satellite-lc train \
  --input data/labeled_curves.jsonl \
  --output artifacts/stable-tumble-v1
```

The snapshot-based model retains its original per-curve stratified split and
binary Stable/Tumble labels. Both training modes write `model.joblib`,
`manifest.json`, and `metrics.json`; source-based training also writes
`rejected.jsonl`. Load joblib artifacts only from a trusted source.

## Tests

```bash
python -m pytest
```