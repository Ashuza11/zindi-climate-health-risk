"""Phase 4 — LightGBM / CatBoost / XGBoost on the Phase 3 feature set.

For each model: (1) short random search over capacity/regularisation, (2) sweep of the
positive-class weight, both scored by composite OOF averaged over 3 CV split seeds;
(3) final fit with the chosen params averaged over 3 model seeds -> OOF + test preds saved
to oof/<model>.csv for blending.

Run: uv run python src/models.py [lgb|cat|xgb ...] [--final-only]
"""
import json
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier

from common import (ROOT, SEED, TARGET, fmt, load_data, log_experiment, make_folds, run_cv,
                    seed_everything, write_submission)
from features import BEST, CAT, FeatureBuilder

CV_SEEDS = (42, 7, 2024)
MODEL_SEEDS = (42, 43, 44)
N_SEARCH = 10
SPW_GRID = (0.7, 0.85, 1.0, 1.15, 1.3, 1.5)
OOF_DIR = ROOT / "oof"
PARAMS_FILE = ROOT / "oof" / "best_params.json"


# ------------------------------------------------------------------ model wrappers
def _fit_lgb(Xtr, y, Xs, p, seed):
    params = dict(objective="binary", n_jobs=4, deterministic=True, force_row_wise=True,
                  verbose=-1, subsample_freq=1, random_state=seed, **p)
    m = lgb.LGBMClassifier(**params).fit(Xtr, y, categorical_feature=CAT)
    return [m.predict_proba(X)[:, 1] for X in Xs]


def _fit_xgb(Xtr, y, Xs, p, seed):
    m = xgb.XGBClassifier(objective="binary:logistic", tree_method="hist",
                          enable_categorical=True, max_cat_to_onehot=4, n_jobs=4,
                          random_state=seed, eval_metric="logloss", **p)
    m.fit(Xtr, y)
    return [m.predict_proba(X)[:, 1] for X in Xs]


def _fit_cat(Xtr, y, Xs, p, seed):
    p = dict(p)
    spw = p.pop("scale_pos_weight", 1.0)
    m = CatBoostClassifier(loss_function="Logloss", random_seed=seed, thread_count=4,
                           verbose=0, allow_writing_files=False, class_weights=[1.0, spw], **p)
    to_str = lambda X: X.assign(**{c: X[c].astype(str) for c in CAT})
    m.fit(to_str(Xtr), y, cat_features=CAT)
    return [m.predict_proba(to_str(X))[:, 1] for X in Xs]


def _fit_lr(Xtr, y, Xs, p, seed):
    """Spline logistic regression — smooth, additive; diversity for the tree blend.
    Every transformer (splines, scaler, one-hot) is fit on the training fold only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
    spline_cols = ["age", "deathdate", "rain_sum_30d", "tavg_30d"]
    cyc = ["month_sin", "month_cos", "doy_sin", "doy_cos"]
    flags = ["is_infant", "is_under5", "is_elderly", "rainy_season"]
    ct = ColumnTransformer([
        ("spl", SplineTransformer(n_knots=p["n_knots"], degree=3), spline_cols),
        ("num", StandardScaler(), cyc + ["age_x_male"]),
        ("cat", OneHotEncoder(drop="if_binary"), CAT + ["season", "ageband_sex"]),
        ("flag", "passthrough", flags),
    ])
    lr = LogisticRegression(C=p["C"], class_weight={0: 1.0, 1: p.get("scale_pos_weight", 1.0)},
                            max_iter=5000)
    m = make_pipeline(ct, lr).fit(Xtr, y)
    return [m.predict_proba(X)[:, 1] for X in Xs]


FITTERS = {"lgb": _fit_lgb, "xgb": _fit_xgb, "cat": _fit_cat, "lr": _fit_lr}

SPACES = {
    "lgb": dict(learning_rate=[0.01, 0.02, 0.03, 0.05], n_estimators=[200, 400, 700],
                num_leaves=[4, 7, 15, 31], min_child_samples=[20, 40, 80],
                subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0],
                reg_lambda=[0.0, 1.0, 5.0]),
    "xgb": dict(learning_rate=[0.01, 0.02, 0.03, 0.05], n_estimators=[200, 400, 700],
                max_depth=[2, 3, 4, 6], min_child_weight=[1, 5, 10],
                subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0],
                reg_lambda=[1.0, 5.0, 10.0]),
    "cat": dict(learning_rate=[0.02, 0.03, 0.05], iterations=[300, 600, 1000],
                depth=[3, 4, 5, 6], l2_leaf_reg=[1, 3, 10], rsm=[0.7, 1.0]),
    "lr": dict(C=[0.03, 0.1, 0.3, 1.0, 3.0], n_knots=[4, 6, 8, 12]),
}
# first candidate of each search = sane defaults, so the search can only help
DEFAULTS = {
    "lgb": dict(learning_rate=0.03, n_estimators=400, num_leaves=15, min_child_samples=30,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=0.0),
    "xgb": dict(learning_rate=0.03, n_estimators=400, max_depth=4, min_child_weight=5,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    "cat": dict(learning_rate=0.03, iterations=600, depth=5, l2_leaf_reg=3, rsm=1.0),
    "lr": dict(C=0.3, n_knots=6),
}


def make_fit_predict(name, params, seeds=(SEED,)):
    def fit_predict(tr, va, te):
        fb = FeatureBuilder(**BEST).fit(tr)
        Xtr = fb.transform(tr)
        Xva, Xte = fb.transform(va)[Xtr.columns], fb.transform(te)[Xtr.columns]
        preds = [FITTERS[name](Xtr, tr[TARGET], [Xva, Xte], params, s) for s in seeds]
        return np.mean([p[0] for p in preds], 0), np.mean([p[1] for p in preds], 0)
    return fit_predict


def evaluate(train, test, name, params):
    ms = [run_cv(train, test, make_fit_predict(name, params),
                 make_folds(train, grouped=True, seed=s), verbose=False)["metrics"]
          for s in CV_SEEDS]
    return {k: float(np.mean([m[k] for m in ms])) for k in ("score", "f1", "auc")}


def search(train, test, name):
    rng = np.random.default_rng(SEED)
    space = SPACES[name]
    cands = [DEFAULTS[name]] + [{k: v[rng.integers(len(v))] for k, v in space.items()}
                                for _ in range(N_SEARCH - 1)]
    best, best_m = None, None
    for i, p in enumerate(cands):
        t = time.time()
        m = evaluate(train, test, name, p)
        print(f"  [{name} search {i:2d}] {m['score']:.4f} F1 {m['f1']:.4f} AUC {m['auc']:.4f} "
              f"({time.time() - t:.0f}s) {p}", flush=True)
        if best_m is None or m["score"] > best_m["score"]:
            best, best_m = p, m
    print(f"  -> best capacity: {best_m['score']:.4f}")
    log_experiment("4", f"{name} search best (spw=1), {N_SEARCH} cands", best_m, json.dumps(best))

    spw_best, spw_m = 1.0, best_m
    for w in SPW_GRID:
        if w == 1.0:
            continue
        m = evaluate(train, test, name, {**best, "scale_pos_weight": w})
        print(f"  [{name} spw {w:.2f}] {m['score']:.4f} F1 {m['f1']:.4f} AUC {m['auc']:.4f}",
              flush=True)
        log_experiment("4", f"{name} scale_pos_weight={w}", m)
        if m["score"] > spw_m["score"]:
            spw_best, spw_m = w, m
    print(f"  -> best scale_pos_weight {spw_best}: {spw_m['score']:.4f}")
    return {**best, "scale_pos_weight": spw_best}


def final(train, test, name, params):
    """3-model-seed average, fold seed 42 -> OOF/test preds for blending."""
    print(f"\n[{name} final]")
    seeds = (SEED,) if name == "lr" else MODEL_SEEDS
    res = run_cv(train, test, make_fit_predict(name, params, seeds),
                 make_folds(train, grouped=True, seed=SEED))
    OOF_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"ID": train["ID"], "oof": res["oof"]}).to_csv(OOF_DIR / f"{name}_oof.csv", index=False)
    pd.DataFrame({"ID": test["ID"], "pred": res["test"]}).to_csv(OOF_DIR / f"{name}_test.csv", index=False)
    m = res["metrics"]
    log_experiment("4", f"{name} FINAL 3-seed avg", m, json.dumps(params))
    write_submission(test, res["test"], f"sub_{name}_{m['score']:.4f}")
    return m


def full_fit(train, test, name, params):
    """Refit on 100% of train (same params, same number of rounds — no early stopping, so
    nothing is tuned on this fit), 3-seed average. Score reported is the CV score of the
    identical recipe; the full fit itself has no holdout."""
    seeds = (SEED,) if name == "lr" else MODEL_SEEDS
    fb = FeatureBuilder(**BEST).fit(train)
    Xtr = fb.transform(train)
    Xte = fb.transform(test)[Xtr.columns]
    pred = np.mean([FITTERS[name](Xtr, train[TARGET], [Xte], params, s)[0] for s in seeds], 0)
    pd.DataFrame({"ID": test["ID"], "pred": pred}).to_csv(OOF_DIR / f"{name}_test_full.csv", index=False)
    return pred


if __name__ == "__main__":
    seed_everything()
    train, test = load_data()
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["lgb", "xgb", "cat", "lr"]
    saved = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    for name in names:
        if "--final-only" not in sys.argv or name not in saved:
            print(f"\n===== {name} =====", flush=True)
            saved[name] = search(train, test, name)
            OOF_DIR.mkdir(exist_ok=True)
            PARAMS_FILE.write_text(json.dumps(saved, indent=2, default=float))
        m = final(train, test, name, saved[name])
        if "--full" in sys.argv:
            pred = full_fit(train, test, name, saved[name])
            write_submission(test, pred, f"sub_{name}_full_{m['score']:.4f}")
