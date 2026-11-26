"""Shared paths, seed, metric, CV harness and IO helpers."""
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SEED = 42
N_SPLITS = 5
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBS = ROOT / "subs"
ID, TARGET = "ID", "is_climate_sensitive"
THRESHOLD = 0.50  # fixed by competition rules — never tune


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------- metric
def comp_metric(y_true, proba) -> dict:
    """final = 0.60 * F1(proba >= 0.5) + 0.40 * ROC_AUC(proba)."""
    proba = np.asarray(proba, dtype=float)
    f1 = f1_score(y_true, (proba >= THRESHOLD).astype(int))
    auc = roc_auc_score(y_true, proba)
    return {"f1": f1, "auc": auc, "score": 0.60 * f1 + 0.40 * auc}


def fmt(m: dict) -> str:
    return f"composite {m['score']:.4f} | F1 {m['f1']:.4f} | AUC {m['auc']:.4f}"


# ---------------------------------------------------------------- data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/test merged with the provided climate features on ID (row-wise join, no stats)."""
    train = pd.read_csv(DATA / "Train.csv")
    test = pd.read_csv(DATA / "Test.csv")
    clim = pd.read_csv(DATA / "climate_features.csv").drop(columns="deathdate")
    train = train.merge(clim, on=ID, how="left", validate="1:1")
    test = test.merge(clim, on=ID, how="left", validate="1:1")
    return train, test


def village_key(location: pd.Series) -> pd.Series:
    """Group key for CV: first comma-separated part of `location` (the village / site).
    Merges spelling variants like the two 'Brac Uganda Iganga Regional Branch' strings."""
    return location.str.split(",").str[0].str.strip().str.lower()


# ---------------------------------------------------------------- CV
def make_folds(df: pd.DataFrame, grouped: bool = True, seed: int = SEED) -> np.ndarray:
    """Return fold index per row. grouped=True holds out whole villages (mirrors the
    spatial train/test split); grouped=False is plain StratifiedKFold for comparison."""
    y = df[TARGET].values
    if grouped:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        splits = cv.split(df, y, groups=village_key(df["location"]))
    else:
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        splits = cv.split(df, y)
    fold = np.full(len(df), -1)
    for k, (_, va) in enumerate(splits):
        fold[va] = k
    return fold


def run_cv(train: pd.DataFrame, test: pd.DataFrame, fit_predict, folds: np.ndarray,
           verbose: bool = True) -> dict:
    """Generic CV harness.

    fit_predict(tr_df, va_df, te_df) -> (va_proba, te_proba). It receives raw dataframes
    so any fitted statistic (encodings, imputation) is computed on tr_df only.
    Returns OOF probabilities, fold-averaged test probabilities and the metric breakdown."""
    oof = np.zeros(len(train))
    te_pred = np.zeros(len(test))
    per_fold = []
    for k in range(folds.max() + 1):
        tr, va = train[folds != k], train[folds == k]
        va_p, te_p = fit_predict(tr.reset_index(drop=True), va.reset_index(drop=True), test)
        oof[folds == k] = va_p
        te_pred += te_p / (folds.max() + 1)
        m = comp_metric(va[TARGET], va_p)
        per_fold.append(m["score"])
        if verbose:
            print(f"  fold {k}: n={len(va):4d} {fmt(m)}")
    m = comp_metric(train[TARGET], oof)
    m["fold_std"] = float(np.std(per_fold))
    if verbose:
        print(f"  OOF   : {fmt(m)} | fold std {m['fold_std']:.4f}")
    return {"oof": oof, "test": te_pred, "metrics": m}


# ---------------------------------------------------------------- submission
def write_submission(test: pd.DataFrame, proba: np.ndarray, name: str) -> Path:
    """TargetF1 and TargetRAUC come from the SAME probability vector."""
    proba = np.asarray(proba, dtype=float)
    sub = pd.DataFrame({ID: test[ID].values,
                        "TargetF1": (proba >= THRESHOLD).astype(int),
                        "TargetRAUC": proba})
    SUBS.mkdir(exist_ok=True)
    path = SUBS / f"{name}.csv"
    sub.to_csv(path, index=False)
    validate_submission(path)
    return path


def validate_submission(path: Path) -> None:
    sample = pd.read_csv(DATA / "SampleSubmission.csv")
    sub = pd.read_csv(path)
    assert list(sub.columns) == list(sample.columns), f"columns {list(sub.columns)}"
    assert len(sub) == len(sample), f"rows {len(sub)} != {len(sample)}"
    assert sub[ID].equals(sample[ID]), "ID order/values differ from SampleSubmission"
    assert sub[ID].is_unique
    assert pd.api.types.is_integer_dtype(sub["TargetF1"]) and set(sub["TargetF1"]) <= {0, 1}
    assert pd.api.types.is_float_dtype(sub["TargetRAUC"]) and sub["TargetRAUC"].between(0, 1).all()
    assert sub.notna().all().all(), "NaNs in submission"
    assert ((sub["TargetRAUC"] >= THRESHOLD).astype(int) == sub["TargetF1"]).all(), \
        "TargetF1 not derived from TargetRAUC at 0.5"
    print(f"  ✓ {path.name}: {len(sub)} rows, columns/IDs/dtypes match SampleSubmission, "
          f"positive rate {sub['TargetF1'].mean():.3f}")


def log_experiment(phase: str, change: str, m: dict, notes: str = "") -> None:
    path = ROOT / "EXPERIMENTS.md"
    if not path.exists():
        path.write_text("# Experiments\n\nAll scores are OOF CV (StratifiedGroupKFold by village, "
                        "5 folds, seed 42) unless stated.\n\n"
                        "| phase | change | OOF composite | F1 | AUC | fold std | notes |\n"
                        "|---|---|---|---|---|---|---|\n")
    with path.open("a") as f:
        f.write(f"| {phase} | {change} | {m['score']:.4f} | {m['f1']:.4f} | {m['auc']:.4f} "
                f"| {m.get('fold_std', float('nan')):.4f} | {notes} |\n")
