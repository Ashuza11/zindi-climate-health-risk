"""Phase 2 — simplest honest baseline: LightGBM, native categoricals, no feature engineering.
Run: uv run python src/baseline.py"""
import lightgbm as lgb
import pandas as pd

from common import (SEED, TARGET, fmt, load_data, log_experiment, make_folds, run_cv,
                    seed_everything, write_submission)

CAT = ["zone", "gender"]
# Excluded: ID; location string / lat / lon (test villages are unseen -> pure memorisation);
# hot_days_30d (constant 0).
DROP = ["ID", TARGET, "location", "latitude", "longitude", "hot_days_30d"]

PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=400, num_leaves=15,
              min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless, row-wise only: date -> one number, strings -> category dtype."""
    X = df.drop(columns=[c for c in DROP if c in df.columns]).copy()
    X["deathdate"] = (pd.to_datetime(X["deathdate"]) - pd.Timestamp("2000-01-01")).dt.days
    for c in CAT:
        X[c] = pd.Categorical(X[c], categories=sorted(set(df[c])))
    return X


def fit_predict(tr, va, te):
    model = lgb.LGBMClassifier(**PARAMS)
    model.fit(prep(tr), tr[TARGET], categorical_feature=CAT)
    return model.predict_proba(prep(va))[:, 1], model.predict_proba(prep(te))[:, 1]


if __name__ == "__main__":
    seed_everything()
    train, test = load_data()
    print("features:", list(prep(train).columns))

    print("\n[plain StratifiedKFold — for comparison only]")
    strat = run_cv(train, test, fit_predict, make_folds(train, grouped=False))

    print("\n[StratifiedGroupKFold by village — the CV we trust]")
    res = run_cv(train, test, fit_predict, make_folds(train, grouped=True))
    m = res["metrics"]

    log_experiment("2", "LGBM baseline, raw cols, no FE", m,
                   f"plain-stratified CV {strat['metrics']['score']:.4f}")
    path = write_submission(test, res["test"], f"sub_baseline_{m['score']:.4f}")
    print(f"\nwrote {path.relative_to(path.parents[1])} | {fmt(m)}")
