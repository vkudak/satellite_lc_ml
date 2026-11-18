# TRAINING

## Train the source-aware model

With `.env` configured, run:

```bash
satellite-lc train --output artifacts/satellite-state-v1
```

Training reads `.env` by default. Use another environment file with
`--env-file /path/to/file.env`.

The source-aware classifier predicts:

| Output class | Synthetic definition | PostgreSQL mapping |
| --- | --- | --- |
| `Stable` | `rotating=false` and `tumbling_active=false` | `stable_status=true` |
| `Rotating` | `rotating=true` and `tumbling_active=false` | `stable_status=false` |
| `Rotating (Tumbling)` | `tumbling_active=true` | Not assigned from PostgreSQL |

When both sources are enabled, real PostgreSQL curves supplement the
synthetic curves. The trainer weights enabled data sources to give them equal
total sample weight in the training partition.

## Training and evaluation split

- Synthetic curves are grouped by spacecraft model and generation run key;
  the seed is used when the run key is absent.
- PostgreSQL curves are grouped by satellite ID where available.
- The grouped split keeps related records together and requires all state
  classes on both sides. Insufficient independent groups produce an explicit
  error rather than a per-curve split.
- Current metrics describe the grouped held-out split. They are not yet a
  final transfer-to-observations study.

## Conditional synthetic-only models

The state model is trained from enabled labeled sources. Additional models
are trained from synthetic records only:

- spin period for `Rotating`;
- precession activity for `Rotating`;
- precession angle and period only when precession is active;
- body shape as separate multi-label classifiers;
- solar-panel count as a discrete classifier.

Tumbling records do not train spin/precession parameter heads. Targets missing
or undefined for a record are not included in that target's training loss.
Heads with insufficient variation or examples are skipped and their reason is
recorded in metrics and the manifest.

No allowed error thresholds are imposed on numeric predictions yet. Their
current evaluation reports MAE and RMSE only. Any later claim that a period or
angle is recoverable within some tolerance must define that tolerance and
measure it on a suitable held-out set.

## Legacy JSONL model

The original binary snapshot workflow remains available:

```bash
satellite-lc train \
  --input data/labeled_curves.jsonl \
  --output artifacts/stable-tumble-binary
```

This legacy model predicts the existing Stable/Tumble labels and does not
include the conditional target models. It is distinct from the source-aware
three-state artifact.

See [OUTPUT.md](./OUTPUT.md) for generated files.
