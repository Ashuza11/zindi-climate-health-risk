# Climate Risk Health Prediction — solution

Binary classification: is a recorded death climate-sensitive?
Score = 0.60 · F1(proba ≥ 0.5) + 0.40 · ROC-AUC(proba).

## Final submissions

| File | Model | OOF CV (composite) | Public LB |
|---|---|---|---|
| `subs/sub_cat_full_0.8198.csv` | (a) best single model — CatBoost refit on 100% of train, 3-seed average | 0.8198 | — |
| `subs/sub_blend_full_0.8213.csv` | (b) equal-weight probability average of LightGBM + XGBoost + CatBoost, each refit on 100% of train | 0.8213 | — |

The OOF score is the 5-fold CV score of the identical recipe (same params, same number of
rounds, no early stopping); the final models are then refit on all training rows.
The fold-averaged versions (`sub_cat_0.8198.csv` public 0.8311, `sub_blend_0.8213.csv`
public 0.8298) differ from the full-train ones on ~1% of labels.

**Best public leaderboard score: 0.8311** (F1 0.8281, AUC 0.8356) with `sub_cat_0.8198.csv`.
The public leaderboard covers only part of the test set, so model choices were made on OOF CV.

`TargetF1 = (TargetRAUC >= 0.5)` from the same probability vector. The threshold is the
fixed 0.5; probabilities are never rescaled, rounded or rank-transformed.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Put the competition files (`Train.csv`, `Test.csv`,
`SampleSubmission.csv`, `climate_features.csv`, dictionaries) in `data/`, untouched.

```bash
uv sync                                         # exact versions from uv.lock (Python 3.10)
uv run python src/models.py lgb xgb cat --final-only --full  # CV + full-train refit, params from oof/best_params.json
uv run python src/blend.py                      # -> subs/sub_blend_full_0.8213.csv (and fold-avg version)
```

`models.py --final-only --full` writes `subs/sub_{lgb,xgb,cat}_*.csv` (fold-averaged) and
`subs/sub_{lgb,xgb,cat}_full_*.csv` (100% train refit) plus predictions in `oof/`;
`blend.py` reads those. Reruns are byte-identical (verified with md5).

To re-run everything from scratch, including the hyperparameter search (~25 min):

```bash
uv run python src/explore.py                    # Phase 1: data report (no model)
uv run python src/baseline.py                   # Phase 2: raw-feature LightGBM baseline
uv run python src/features.py --batches         # Phase 3: feature-batch comparison table
uv run python src/models.py                     # Phase 4: search + class weight + final fits
uv run python src/blend.py                      # Phase 5: blend
```

## Approach

**Validation.** Test villages do not appear in train (0% coordinate overlap, 2.5% location
overlap), so CV is `StratifiedGroupKFold(5, shuffle=True, random_state=42)` grouped by village
(first part of `location`). Feature and parameter decisions use the mean OOF composite over
3 split seeds (42, 7, 2024).

**Features** (`src/features.py`) — only the provided data, no external datasets:
- age, age bands (infant / under-5 / … / 65+), elderly flag, age × sex
- date: raw day index, year, month, day-of-year, sin/cos encodings, Uganda seasons
  (long rains Mar–May, short rains Sep–Nov)
- climate: `rain_sum_30d`, `tavg_30d` (the other climate columns, anomalies and interactions
  were tested and lowered CV — see `EXPERIMENTS.md`)
- `zone`, `gender` as categoricals
- dropped: `location`, `latitude`, `longitude`, `elevation`, `slope` (site identifiers that do
  not transfer to unseen villages), `hot_days_30d` (constant)

Any fitted statistic lives in `FeatureBuilder.fit()` and is fit on the training fold only.

**Models** (`src/models.py`): LightGBM, XGBoost, CatBoost. 10-candidate random search per model,
then a sweep of the positive-class weight (`scale_pos_weight` / CatBoost `class_weights`)
scored on the composite metric — the only lever used on F1. Final models average 3 seeds
(42, 43, 44); test predictions are the average of the 5 fold models.

**Blend** (`src/blend.py`): weighted average of probabilities. A spline logistic regression (`models.py lr`, OOF 0.8145) was tested as a 4th member and gave no gain, so it is excluded. Equal weights are kept because
the best simplex-grid weights beat them by less than the 0.002 noise margin.

## Reproducibility
- `SEED = 42` (`src/common.py`); every model receives an explicit seed; LightGBM
  `deterministic=True`; fixed thread counts.
- Dependencies pinned in `uv.lock`. Open-source packages only, no AutoML.
- `common.validate_submission` checks row count, column names, ID order vs
  `SampleSubmission.csv`, dtypes, and that `TargetF1` equals `TargetRAUC >= 0.5`.

## Layout
```
data/                 competition files (not modified)
src/common.py         paths, SEED, metric, grouped CV harness, submission IO/validation
src/explore.py        Phase 1 data report
src/baseline.py       Phase 2 baseline
src/features.py       Phase 3 fold-safe feature builder
src/models.py         Phase 4 models, search, class weights
src/blend.py          Phase 5 blend
oof/                  tuned params + OOF/test predictions
subs/                 submissions, named sub_<phase>_<OOF score>.csv
EXPERIMENTS.md        every experiment, including failed ones
```
