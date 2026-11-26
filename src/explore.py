"""Phase 1 — data understanding. No modelling. Run: uv run python src/explore.py"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TARGET = "is_climate_sensitive"
pd.set_option("display.width", 200, "display.max_columns", 50, "display.max_rows", 200)


def hdr(t):
    print(f"\n{'=' * 8} {t} {'=' * 8}")


train = pd.read_csv(DATA / "Train.csv")
test = pd.read_csv(DATA / "Test.csv")
sub = pd.read_csv(DATA / "SampleSubmission.csv")
clim = pd.read_csv(DATA / "climate_features.csv")

hdr("SHAPES")
print(f"train {train.shape} | test {test.shape} | sample_sub {sub.shape} | climate {clim.shape}")
print("sample_sub IDs == test IDs (same order):", sub["ID"].equals(test["ID"]))
print("ID unique train/test:", train.ID.is_unique, test.ID.is_unique,
      "| overlap:", len(set(train.ID) & set(test.ID)))
cid = set(clim.ID)
print("climate covers train:", train.ID.isin(cid).mean(), "test:", test.ID.isin(cid).mean(),
      "| climate dup IDs:", clim.ID.duplicated().sum())
m = train[["ID", "deathdate"]].merge(clim[["ID", "deathdate"]], on="ID", suffixes=("", "_c"))
print("climate deathdate matches train deathdate:", (m.deathdate == m.deathdate_c).mean())

hdr("COLUMN PROFILE (train + climate merged)")
full = train.merge(clim.drop(columns="deathdate"), on="ID", how="left")
fullt = test.merge(clim.drop(columns="deathdate"), on="ID", how="left")
prof = pd.DataFrame({
    "dtype": full.dtypes.astype(str),
    "miss%_tr": (full.isna().mean() * 100).round(1),
    "miss%_te": (fullt.reindex(columns=full.columns).isna().mean() * 100).round(1),
    "nunique": full.nunique(),
    "example": full.iloc[0],
})
num = full.select_dtypes("number")
prof["min"] = num.min().round(2)
prof["median"] = num.median().round(2)
prof["max"] = num.max().round(2)
print(prof)

hdr("CATEGORICALS")
for c in ["zone", "gender"]:
    print(pd.concat([train[c].value_counts(dropna=False).rename("train"),
                     test[c].value_counts(dropna=False).rename("test")], axis=1))
loc = train.location.str.split(",", expand=True).apply(lambda s: s.str.strip())
loc.columns = [f"loc{i}" for i in range(loc.shape[1])]
print("location parts:", loc.shape[1], "| nunique per part:", loc.nunique().to_dict())
print("district (part 1) counts:\n", loc.loc1.value_counts().head(15))
print("country (last part):", loc.iloc[:, -1].value_counts().to_dict())

hdr("TARGET")
print(train[TARGET].value_counts(), "\npositive rate:", round(train[TARGET].mean(), 4))

hdr("LEAKAGE / SIGNAL CHECK — univariate AUC of each numeric col vs target")
from sklearn.metrics import roc_auc_score
y = full[TARGET]
rows = []
for c in full.select_dtypes("number").columns.drop(TARGET):
    x = full[c]
    ok = x.notna()
    if x[ok].nunique() > 1:
        a = roc_auc_score(y[ok], x[ok])
        rows.append((c, round(max(a, 1 - a), 4), round(ok.mean(), 3)))
print(pd.DataFrame(rows, columns=["col", "auc(|dir|)", "coverage"]).sort_values("auc(|dir|)", ascending=False).to_string(index=False))
print("\ntarget rate by zone:\n", train.groupby("zone")[TARGET].agg(["mean", "size"]))
print("target rate by gender:\n", train.groupby("gender", dropna=False)[TARGET].agg(["mean", "size"]))
train["_d"] = loc.loc1
print("target rate by district:\n", train.groupby("_d")[TARGET].agg(["mean", "size"]).sort_values("size", ascending=False).head(10))
g = train.groupby("location")[TARGET].agg(["mean", "size"])
print(f"locations: {len(g)} | with >=5 rows: {(g['size'] >= 5).sum()} | "
      f"pure (rate 0 or 1, >=5 rows): {((g['size'] >= 5) & g['mean'].isin([0, 1])).sum()}")
# exact-duplicate feature rows with conflicting labels => irreducible noise / leakage hints
feat = [c for c in train.columns if c not in ("ID", TARGET, "_d")]
d = train[train.duplicated(feat, keep=False)]
print("rows that duplicate another row on all features:", len(d),
      "| groups with conflicting labels:", (d.groupby(feat, dropna=False)[TARGET].nunique() > 1).sum())

hdr("AGE")
print(train.age.describe())
train["_ab"] = pd.cut(train.age, [-1, 1, 5, 15, 30, 50, 65, 200], labels=["<1", "1-4", "5-14", "15-29", "30-49", "50-64", "65+"])
print(train.groupby("_ab", observed=True)[TARGET].agg(["mean", "size"]))
print("non-integer ages:", (train.age.dropna() % 1 != 0).sum())

hdr("DATES")
for n, df in [("train", train), ("test", test)]:
    dd = pd.to_datetime(df.deathdate, errors="coerce")
    print(f"{n}: {dd.min().date()} -> {dd.max().date()} | unparsable: {dd.isna().sum() - df.deathdate.isna().sum()}")
dd = pd.to_datetime(train.deathdate)
print("target rate by year:\n", train.groupby(dd.dt.year)[TARGET].agg(["mean", "size"]).T)
print("target rate by month:\n", train.groupby(dd.dt.month)[TARGET].agg(["mean", "size"]).T)
print("test year counts:", pd.to_datetime(test.deathdate).dt.year.value_counts().sort_index().to_dict())

hdr("TRAIN/TEST OVERLAP")
for c in ["location", "deathdate"]:
    print(f"{c}: test values seen in train = {test[c].isin(set(train[c])).mean():.3f} "
          f"(test nunique {test[c].nunique()})")
ll = lambda df: df.latitude.round(5).astype(str) + "_" + df.longitude.round(5).astype(str)
print("lat/lon pair: test seen in train =", round(ll(test).isin(set(ll(train))).mean(), 3),
      "| train unique coords:", ll(train).nunique())
print("locations per coord (train):", train.groupby(ll(train)).location.nunique().max())
