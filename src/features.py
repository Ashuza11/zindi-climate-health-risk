"""Phase 3 — feature engineering, evaluated in batches.

Every feature is either row-wise (stateless) or fitted on the training fold only via
FeatureBuilder.fit(tr) -> transform(df). Nothing is computed on full train before splitting.
Run: uv run python src/features.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from common import (SEED, TARGET, comp_metric, load_data, log_experiment, make_folds, run_cv,
                    seed_everything)

CAT = ["zone", "gender"]
BASE_DROP = ["ID", TARGET, "location", "latitude", "longitude", "hot_days_30d"]
CLIMATE = ["avg_temperature", "max_temperature", "min_temperature", "precipitation",
           "rain_sum_7d", "rain_sum_30d", "rain_sum_90d", "rain_days_30d", "max_daily_rain_30d",
           "tavg_7d", "tavg_30d", "tavg_90d", "tmax_30d", "tmin_30d", "temp_range_mean_30d",
           "ndvi_30d", "ndvi_90d"]


# ------------------------------------------------------------ stateless (row-wise) features
def add_age(df):
    a = df["age"]
    df["age_band"] = np.select([a < 1, a < 5, a < 15, a < 30, a < 50, a < 65], [0, 1, 2, 3, 4, 5], 6)
    df["is_infant"] = (a < 1).astype(int)
    df["is_under5"] = (a < 5).astype(int)
    df["is_elderly"] = (a >= 65).astype(int)
    male = (df["gender"] == "Male").astype(int)
    df["age_x_male"] = a * male
    df["ageband_sex"] = df["age_band"] * 2 + male
    return df


def add_time(df):
    d = pd.to_datetime(df["deathdate"])
    df["year"] = d.dt.year
    df["month"] = d.dt.month
    df["doy"] = d.dt.day_of_year
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    # Uganda: long rains Mar-May, short rains Sep-Nov
    df["season"] = df["month"].map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                                    6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3})
    df["rainy_season"] = df["season"].isin([1, 3]).astype(int)
    return df


def add_climate_deltas(df):
    """Within-row climate dynamics: recent vs longer-run conditions."""
    df["tavg_7d_minus_90d"] = df["tavg_7d"] - df["tavg_90d"]
    df["tavg_30d_minus_90d"] = df["tavg_30d"] - df["tavg_90d"]
    df["rain_7d_share_30d"] = df["rain_sum_7d"] / (df["rain_sum_30d"] + 1)
    df["rain_30d_share_90d"] = df["rain_sum_30d"] / (df["rain_sum_90d"] + 1)
    df["ndvi_30d_minus_90d"] = df["ndvi_30d"] - df["ndvi_90d"]
    df["temp_range_day"] = df["max_temperature"] - df["min_temperature"]
    return df


def add_interactions(df):
    df["under5_x_rainy"] = df["is_under5"] * df["rainy_season"]
    df["under5_x_rain30"] = df["is_under5"] * df["rain_sum_30d"]
    df["under5_x_tavg30"] = df["is_under5"] * df["tavg_30d"]
    df["ageband_x_season"] = df["age_band"] * 4 + df["season"]
    return df


# ------------------------------------------------------------ fitted (fold-safe) features
AGE_EDGES = [1, 5, 15, 30, 50, 65]


def _days(s):
    return pd.to_datetime(s).values.astype("datetime64[D]").astype(np.int64)


def local_target_rate(q_days, q_band, q_vil, r_days, r_band, r_vil, r_y, window, prior, m=5.0):
    """Smoothed label rate of reference rows in the same age band within ±window days,
    excluding rows from the query's own village (q_vil=None -> no exclusion)."""
    mask = (np.abs(q_days[:, None] - r_days[None, :]) <= window) & (q_band[:, None] == r_band[None, :])
    if q_vil is not None:
        mask &= q_vil[:, None] != r_vil[None, :]
    n = mask.sum(1)
    s = mask.astype(np.float32) @ r_y.astype(np.float32)
    pri = prior[q_band]
    return (s + m * pri) / (n + m)


class FeatureBuilder:
    """Holds the feature config; fit() learns statistics from the training fold only."""

    def __init__(self, age=False, time=False, deltas=False, anomalies=False, interactions=False,
                 local_te=(), drop_raw_date=False, extra_drop=()):
        self.local_te = tuple(local_te)  # windows (days) for age-band x time target rates
        self.cfg = dict(age=age, time=time, deltas=deltas, anomalies=anomalies,
                        interactions=interactions)
        self.drop_raw_date = drop_raw_date
        self.extra_drop = list(extra_drop)

    def _rowwise(self, df):
        df = df.copy()
        if self.cfg["age"] or self.cfg["interactions"]:
            df = add_age(df)
        if self.cfg["time"] or self.cfg["anomalies"] or self.cfg["interactions"]:
            df = add_time(df)
        if self.cfg["deltas"]:
            df = add_climate_deltas(df)
        if self.cfg["interactions"]:
            df = add_interactions(df)
        return df

    def fit(self, tr):
        df = self._rowwise(tr)
        if self.cfg["anomalies"]:
            # month climatology of each climate column, from the training fold only
            self.clim_ = df.groupby("month")[CLIMATE].mean()
        if self.local_te:
            from common import village_key
            self.r_days_ = _days(tr["deathdate"])
            self.r_band_ = np.digitize(tr["age"].values, AGE_EDGES)
            self.r_vil_ = village_key(tr["location"]).values
            self.r_y_ = tr[TARGET].values
            self.prior_ = np.array([self.r_y_[self.r_band_ == b].mean() if (self.r_band_ == b).any()
                                    else self.r_y_.mean() for b in range(len(AGE_EDGES) + 1)])
            self.fit_ids_ = set(tr["ID"])
        return self

    def transform(self, df):
        df = self._rowwise(df)
        if self.cfg["anomalies"]:
            mu = self.clim_.reindex(df["month"]).set_index(df.index)
            for c in CLIMATE:
                df[f"{c}_anom"] = df[c] - mu[c]
        if self.local_te:
            from common import village_key
            q_band = np.digitize(df["age"].values, AGE_EDGES)
            # rows the encoder was fitted on: leave-own-village-out (mimics unseen test villages)
            in_fit = df["ID"].isin(self.fit_ids_).values
            assert in_fit.all() or not in_fit.any(), "mixed fit/non-fit rows"
            q_vil = village_key(df["location"]).values if in_fit.all() else None
            for w in self.local_te:
                df[f"lte_band_{w}d"] = local_target_rate(
                    _days(df["deathdate"]), q_band, q_vil, self.r_days_, self.r_band_,
                    self.r_vil_, self.r_y_, w, self.prior_)
        df["deathdate"] = (pd.to_datetime(df["deathdate"]) - pd.Timestamp("2000-01-01")).dt.days
        drop = BASE_DROP + self.extra_drop + (["deathdate"] if self.drop_raw_date else [])
        X = df.drop(columns=[c for c in drop if c in df.columns])
        for c in CAT:
            X[c] = pd.Categorical(X[c], categories=["Female", "Male"] if c == "gender"
                                  else ["Peri_urban", "Rural"])
        return X


LGB_PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=400, num_leaves=15,
                  min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True,
                  verbose=-1)


def make_fit_predict(builder_kwargs, params=None):
    params = {**LGB_PARAMS, **(params or {})}

    def fit_predict(tr, va, te):
        fb = FeatureBuilder(**builder_kwargs).fit(tr)
        Xtr = fb.transform(tr)
        m = lgb.LGBMClassifier(**params).fit(Xtr, tr[TARGET], categorical_feature=CAT)
        return (m.predict_proba(fb.transform(va)[Xtr.columns])[:, 1],
                m.predict_proba(fb.transform(te)[Xtr.columns])[:, 1])
    return fit_predict


def evaluate(train, test, builder_kwargs, params=None, cv_seeds=(42, 7, 2024)):
    """Mean OOF metrics over several fold-split seeds (reduces split noise)."""
    ms = []
    for s in cv_seeds:
        r = run_cv(train, test, make_fit_predict(builder_kwargs, params),
                   make_folds(train, grouped=True, seed=s), verbose=False)
        ms.append(r["metrics"])
    out = {k: float(np.mean([m[k] for m in ms])) for k in ("score", "f1", "auc")}
    out["fold_std"] = float(np.std([m["score"] for m in ms]))  # across-split std here
    return out


# Best set after Phase 3 (see EXPERIMENTS.md): age + time + two core climate columns.
SMALL_CLIMATE_DROP = [c for c in CLIMATE + ["elevation", "slope"]
                      if c not in ("rain_sum_30d", "tavg_30d")]
BEST = dict(age=True, time=True, extra_drop=SMALL_CLIMATE_DROP)

if __name__ == "__main__":
    import sys
    from common import fmt, write_submission
    seed_everything()
    train, test = load_data()
    if "--batches" in sys.argv:  # reproduce the Phase 3 batch table
        batches = [
            ("baseline (raw)", {}),
            ("+ age bands, age x sex", dict(age=True)),
            ("+ time (year/month/season/cyclical)", dict(age=True, time=True)),
            ("+ climate deltas", dict(age=True, time=True, deltas=True)),
            ("+ month-climatology anomalies", dict(age=True, time=True, deltas=True, anomalies=True)),
            ("+ age x season/climate interactions",
             dict(age=True, time=True, deltas=True, anomalies=True, interactions=True)),
            ("age+time, climate -> rain30+tavg30 only", BEST),
        ]
        for name, kw in batches:
            m = evaluate(train, test, kw)
            print(f"{name:42s} composite {m['score']:.4f} F1 {m['f1']:.4f} AUC {m['auc']:.4f}")
    else:  # final submission with the best feature set
        res = run_cv(train, test, make_fit_predict(BEST), make_folds(train, grouped=True))
        m = res["metrics"]
        path = write_submission(test, res["test"], f"sub_features_{m['score']:.4f}")
        print(f"wrote {path.name} | {fmt(m)}")
