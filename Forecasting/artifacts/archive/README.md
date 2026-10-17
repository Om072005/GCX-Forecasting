# Archived artifacts

Checkpoints and preprocessors from earlier training runs, newest last. Live artifacts stay at
`artifacts/models`, `artifacts/preprocessing_v2` and `artifacts/reports` — those three paths are
referenced by `src/config.py` and **must not be renamed or moved**.

Directories are named `<date>_<dataset generation>_<what the run was>`. The dataset generation is
the part that matters: **a checkpoint is only usable with the dataset generation it was trained
on**, because the irradiance calibration differs between them, and a mismatch produces confident
wrong numbers with no error.

## Dataset generations

| Generation | Built | Shape | Irradiance calibration |
|---|---|---|---|
| `dataset-v1` | 2026-08-07 | 180 users, 3.16M rows, Mumbai localities only; Pune and Nagpur one coordinate each | Single Maharashtra-wide monthly vector |
| `dataset-v2` | 2026-08-28 | 246 users, 4.32M rows, 139 localities / 27 zones across Mumbai, Pune, Nashik, Nagpur | Per climate region (konkan / ghat / desh / rain_shadow / vidarbha), resolved from coordinates |

## Chronology

### `2026-08-09_dataset-v1_week-tuning-interim/`
Interim snapshot taken during the week-horizon capacity sweep. `day` and `month` are the
2026-08-07 originals; `week` is a mid-sweep checkpoint that was superseded. Carries its own
`preprocessing_v2`. Kept for the sweep record only — superseded by the entry below.

### `2026-08-28_dataset-v1_final-pre-rebuild/`
The last `dataset-v1` state, and the one that was serving in production up to the district
rebuild. Trained 2026-08-07 (`day`, `month`) and 2026-08-09 (`week`, `week_prod`); archived
2026-08-28 immediately before the rebuild. Content is byte-identical to what was live.

**These are the checkpoints the CHANGELOG's 2026-08-28 entry invalidates.** They were trained
against the single-vector calibration, so running them through the current `src/physics.py`
feeds them irradiance they never saw. Restore them only alongside a `dataset-v1` checkout of
`physics.py` — never on their own.

### Live: `artifacts/models` + `artifacts/preprocessing_v2`
`dataset-v2` once retraining completes. Until then the live directory still holds the
`dataset-v1` checkpoints above and is **inconsistent with the current serving path**.

## Restoring a set

Both halves move together — a checkpoint and the preprocessors fitted with it are one unit, and
mixing generations silently misaligns the feature matrix:

```bash
cp artifacts/archive/<dir>/models/*            artifacts/models/
cp artifacts/archive/<dir>/preprocessing_v2/*  artifacts/preprocessing_v2/
```
