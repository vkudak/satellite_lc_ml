# INFERENCE

## Predict from a synthetic CSV

Train a source-aware model first. The model artifact must have been produced
by `satellite-lc train` without `--input`.

Apply it to one generator CSV:

```bash
satellite-lc predict \
  --model artifacts/satellite-state-v1/model.joblib \
  --input data/synth-a/curve.csv
```

Prediction reads only the CSV. It does not need the same-stem JSON sidecar,
because that file contains ground-truth labels and must not be used as input.
The CSV must have the generator columns used during training, at least 10
valid samples, finite values, and matching geometry/signal arrays.

## Predict from a PostgreSQL curve

Set `PGHOST`, `PGPORT` (optional; defaults to `5432`), `PGDATABASE`, `PGUSER`,
`PGPASSWORD`, and optionally `PGSSLMODE` in `.env`, then pass the database
light-curve ID as the input:

```bash
satellite-lc predict \
  --model artifacts/satellite-state-v1/model.joblib \
  --input pg_lc_id=321 \
  --env-file .env
```

`--env-file` defaults to `.env`. The command fetches only the requested curve,
using a read-only database transaction. It uses its observation times,
magnitudes, and optional magnitude errors; database labels and confidence are
not required. Geometry unavailable for database curves is treated as
unavailable, consistent with database-source training.
When magnitude errors are absent, source-aware feature extraction assumes
0.05 mag for uncertainty-weighted features and marks the errors as unavailable.

The command prints JSON similar to:

```json
{
  "predicted_state": "Rotating",
  "state_probabilities_percent": {
    "Stable": 8.4,
    "Rotating": 87.1,
    "Rotating (Tumbling)": 4.5
  },
  "conditional_predictions": {
    "spin_period_s": {"estimate": 21.3, "unit": "s"},
    "precession_active": {
      "predicted": true,
      "probabilities_percent": {"inactive": 12.0, "active": 88.0}
    },
    "precession_angle_deg": {"estimate": 16.8, "unit": "deg"},
    "precession_period_s": {"estimate": 54.2, "unit": "s"},
    "body_shape": {
      "predicted": ["cylinder"],
      "probabilities_percent": {"cube": 17.0, "cylinder": 78.0}
    },
    "solar_panel_count": {
      "predicted": 2,
      "probabilities_percent": {"0": 3.0, "1": 8.0, "2": 89.0}
    }
  },
  "probability_note": "Percentages are LightGBM predict_proba scores and have not been calibrated."
}
```

Numbers above illustrate the output format only; they are not measured
performance or guaranteed accuracy.

Spin period is returned only when the predicted state is `Rotating`.
Precession and its period/angle are returned conditionally; precession
parameters appear only when the precession head predicts active. Tumbling
predictions do not include spin or precession estimates. Shape categories
with scores of at least 50% are listed as predicted.

Classification percentages are uncalibrated model scores, not calibrated
probabilities. The numeric spin/precession estimates are point predictions;
the model does not currently return a probability, uncertainty, or prediction
interval for them. Do not interpret regression values as a confidence level.

## Python API

For a database curve already represented in the exported record format:

```python
from joblib import load

from satellite_lc_ml.inference import predict_record

artifact = load("artifacts/satellite-state-v1/model.joblib")
curve = {
    "source": "postgresql",
    "time_seconds": [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0],
    "mag": [12.1, 12.0, 12.2, 12.4, 12.1, 11.9, 12.0, 12.3, 12.2, 12.1],
    "mag_err": [0.05] * 10,
    "geometry": {},
}
result = predict_record(curve, artifact)
print(result["predicted_state"])
print(result["state_probabilities_percent"])
print(result["conditional_predictions"])
```

The arrays in this example are illustrative. Supply at least 10 actual
observations and their corresponding seconds, magnitudes, and optional
magnitude uncertainties. Geometry unavailable for real curves is left empty;
the model represents those fields as unavailable rather than inventing
measurements.

Use the convenience loader when loading an artifact from disk:

```python
from satellite_lc_ml.inference import load_model_artifact, predict_record

artifact = load_model_artifact("artifacts/satellite-state-v1/model.joblib")
result = predict_record(curve, artifact)
```

`load_model_artifact` uses joblib and therefore has the same trusted-artifact
requirement as loading it directly.

## Legacy artifacts

Artifacts created with `satellite-lc train --input ...` are binary snapshot
models and do not contain the source-aware class names or target heads. The
`predict` command is for source-aware artifacts only.
