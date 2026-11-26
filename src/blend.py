"""Phase 5 — blend LightGBM / XGBoost / CatBoost out-of-fold probabilities.

Weighted average of PROBABILITIES (not ranks): rank-averaging maps predictions to a uniform
[0,1] scale, so `>= 0.5` would label exactly 50% positive — that is an implicit threshold
change, which the rules forbid, and it wrecks F1 on a ~65%-positive target.

Weights: grid over the simplex (step 0.1), scored by OOF composite. Equal weights are kept
unless the best grid point beats them by more than NOISE (weights fitted on 3k rows overfit).
Run (after models.py): uv run python src/blend.py
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common import (ROOT, TARGET, comp_metric, fmt, load_data, log_experiment,
                    write_submission)

MODELS = ["lgb", "xgb", "cat"]
NOISE = 0.002
OOF_DIR = ROOT / "oof"


def load_preds(train, test, full=False):
    oof = np.column_stack([pd.read_csv(OOF_DIR / f"{m}_oof.csv").set_index("ID").loc[train["ID"], "oof"]
                           for m in MODELS])
    te = np.column_stack([pd.read_csv(OOF_DIR / (f"{m}_test_full.csv" if full else f"{m}_test.csv")).set_index("ID").loc[test["ID"], "pred"]
                          for m in MODELS])
    return oof, te


if __name__ == "__main__":
    train, test = load_data()
    y = train[TARGET].values
    oof, te = load_preds(train, test)

    print("OOF correlation:\n", pd.DataFrame(oof, columns=MODELS).corr().round(3))
    for i, m in enumerate(MODELS):
        print(f"  {m:4s} {fmt(comp_metric(y, oof[:, i]))}")

    rank = np.mean([rankdata(oof[:, i]) / len(oof) for i in range(len(MODELS))], 0)
    print(f"  rank-avg (shown for reference, NOT used) {fmt(comp_metric(y, rank))}"
          f" | pos rate {np.mean(rank >= 0.5):.2f}")

    eq = np.full(len(MODELS), 1 / len(MODELS))
    m_eq = comp_metric(y, oof @ eq)
    print(f"  equal-weight prob avg {fmt(m_eq)}")

    grid = [np.array(w) / 10 for w in itertools.product(range(11), repeat=len(MODELS)) if sum(w) == 10]
    scored = sorted(((comp_metric(y, oof @ w)["score"], tuple(w)) for w in grid), reverse=True)
    best_s, best_w = scored[0]
    print(f"  best grid weights {dict(zip(MODELS, best_w))}: composite {best_s:.4f}")

    w = np.array(best_w) if best_s - m_eq["score"] > NOISE else eq
    m = comp_metric(y, oof @ w)
    m["fold_std"] = float("nan")
    label = "grid" if w is not eq else "equal (grid gain within noise)"
    print(f"\nBLEND weights={dict(zip(MODELS, np.round(w, 2)))} [{label}] -> {fmt(m)}")
    log_experiment("5", f"prob-avg blend {dict(zip(MODELS, np.round(w, 2).tolist()))}", m, label)
    write_submission(test, te @ w, f"sub_blend_{m['score']:.4f}")
    if all((OOF_DIR / f"{n}_test_full.csv").exists() for n in MODELS):
        _, te_full = load_preds(train, test, full=True)
        write_submission(test, te_full @ w, f"sub_blend_full_{m['score']:.4f}")
