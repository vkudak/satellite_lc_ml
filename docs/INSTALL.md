# INSTALL

## Requirements

- Python 3.10 or newer.
- PostgreSQL credentials only if PostgreSQL curves are enabled.
- Synthetic data from `blender_synth_lc` for the source-based three-state
  model.

## Create the environment

Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
```

Activate it when convenient:

```bash
source .venv/bin/activate
```

The CLI is installed as `satellite-lc`, or can be run as
`.venv/bin/satellite-lc`.

## Configure training sources

Copy `.env.example` to `.env`. The example selects synthetic-only training:

```env
LC_DB=false
LC_SYNTH=true
LC_SYNTH_DIR=["data/synth-a","data/synth-b"]
```

`LC_SYNTH_DIR` is a JSON array of existing directories. Each directory is
searched for top-level generator CSV files. Training expects a same-stem JSON
sidecar for each CSV.

PostgreSQL is disabled by default. To use it as an additional source, set
`LC_DB=true` and provide `PGHOST`, `PGDATABASE`, `PGUSER`, and `PGPASSWORD`.
`PGPORT` defaults to `5432`; `PGSSLMODE` is optional. Training refuses
PostgreSQL-only source selection: set `LC_SYNTH=true` as well. Use a dedicated
read-only database user.

`export-db` is a separate snapshot-export operation and requires `LC_DB=true`.
It does not require the synthetic source to be enabled:

```bash
satellite-lc export-db --output data/labeled_curves.jsonl
```

## Install for development

The test dependency is installed with the `.[test]` extra. Run the tests with:

```bash
.venv/bin/python -m pytest
```

See [TRAINING.md](./TRAINING.md) to start training and
[INFERENCE.md](./INFERENCE.md) to apply a trained artifact to a curve.
