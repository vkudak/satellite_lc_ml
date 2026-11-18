# OUTPUT

## Training artifact directory

Source-aware training creates the directory passed to `--output`:

```text
artifacts/satellite-state-v1/
├── model.joblib
├── manifest.json
├── metrics.json
└── rejected.jsonl
```

### `model.joblib`

Trusted Python joblib artifact containing:

- `model`: the three-state LightGBM classifier;
- `feature_names`: feature names and their required order;
- `class_names`: `Stable`, `Rotating`, `Rotating (Tumbling)`;
- `target_models`: available conditional synthetic-only models.

Joblib deserialization can execute code. Load artifacts only from a trusted
source and do not accept arbitrary user-uploaded model files.

### `manifest.json`

Describes the state target and class mapping, feature names, enabled sources,
input and loaded counts, exclusion reasons, per-source and combined class
counts, synthetic directories, grouped split policy, source weighting,
auxiliary target definitions/status, and library versions.

### `metrics.json`

Contains overall and per-source held-out state classification metrics,
including balanced accuracy, per-class precision/recall/F1, confusion matrix,
and class/split counts. Auxiliary-target sections report their own sample
counts and metrics:

- numeric regression: MAE and RMSE;
- precession activity, body shape, panel count: classification metrics;
- skipped heads: explicit status and reason.

No tolerance-based accuracy is reported for numeric targets yet.

### `rejected.jsonl`

One JSON object per PostgreSQL or synthetic record excluded during source
loading. Each entry identifies the source, record/file, rejection reason, and
detail. The source files are read-only inputs and are not rewritten.

## PostgreSQL export files

`satellite-lc export-db --output data/labeled_curves.jsonl` creates:

- `labeled_curves.jsonl`: portable labeled curve records;
- `labeled_curves.manifest.json`: export counts and exclusions;
- `labeled_curves.rejected.jsonl`: excluded record IDs and reasons.

This snapshot can be used by the legacy binary training mode. It is not the
source-aware three-state training artifact.

## Prediction output

`satellite-lc predict` writes one JSON object to stdout. State and discrete
target scores are percentages derived from LightGBM `predict_proba`; they are
not calibrated probabilities and should not be interpreted as guaranteed
frequentist confidence. Numeric regression heads return point estimates only,
not probabilities or prediction intervals.

See [INFERENCE.md](./INFERENCE.md) for a runnable example and interpretation.
