# Experiments

All scores are OOF CV (StratifiedGroupKFold by village, 5 folds, seed 42) unless stated.

| phase | change | OOF composite | F1 | AUC | fold std | notes |
|---|---|---|---|---|---|---|
| 2 | LGBM baseline, raw cols, no FE | 0.8053 | 0.8042 | 0.8069 | 0.0099 | plain-stratified CV 0.8027 |
| 3 | (Phase 3 rows below: mean OOF over 3 CV split seeds 42/7/2024) | | | | | |
| 3 | raw baseline, 3-seed mean | 0.8020 | 0.7986 | 0.8071 | 0.0024 | reference for deltas |
| 3 | + age bands, infant/under5/elderly, age x sex | 0.8029 | 0.7996 | 0.8079 | 0.0010 | +0.0009, kept (noise-level) |
| 3 | + year/month/doy/sin-cos/UG rainy seasons | 0.8061 | 0.8032 | 0.8105 | 0.0022 | +0.0032, kept |
| 3 | + climate deltas (7d-90d temp, rain shares, ndvi diff) | 0.8022 | 0.7990 | 0.8070 | 0.0009 | -0.0039, DROPPED |
| 3 | + month-climatology anomalies (fold-fitted) | 0.7978 | 0.7940 | 0.8035 | 0.0008 | -0.0044, DROPPED |
| 3 | + age x season / age x climate interactions | 0.8002 | 0.7973 | 0.8046 | 0.0009 | DROPPED |
| 3 | age+time, NO climate at all | 0.8015 | 0.7959 | 0.8098 | 0.0017 | some climate helps |
| 3 | age+time, rain only | 0.8047 | 0.8000 | 0.8118 | 0.0009 | |
| 3 | age+time, temperature only | 0.8030 | 0.7981 | 0.8102 | 0.0014 | |
| 3 | **age+time, climate = rain_sum_30d + tavg_30d** | **0.8071** | 0.8026 | 0.8138 | 0.0016 | BEST, +0.0051 vs raw |
| 3 | best + local target rate (age band x ±60d, other villages, fold-safe) | 0.8072 | 0.8027 | 0.8140 | 0.0011 | no gain (model already has year x age), DROPPED |
| 3 | best + local target rate 30/90d | 0.8013 | 0.7967 | 0.8083 | 0.0007 | DROPPED |
| 3 | village death-clustering counts (univariate check only) | - | - | ~0.50-0.53 | - | no signal, not modelled |
| 4 | lgb search best (spw=1), 10 cands | 0.8171 | 0.8149 | 0.8202 | nan | {"learning_rate": 0.03, "n_estimators": 200, "num_leaves": 4, "min_child_samples": 40, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0} |
| 4 | lgb scale_pos_weight=0.7 | 0.7979 | 0.7829 | 0.8205 | nan |  |
| 4 | lgb scale_pos_weight=0.85 | 0.8097 | 0.8026 | 0.8205 | nan |  |
| 4 | lgb scale_pos_weight=1.15 | 0.8195 | 0.8193 | 0.8199 | nan |  |
| 4 | lgb scale_pos_weight=1.3 | 0.8191 | 0.8185 | 0.8200 | nan |  |
| 4 | lgb scale_pos_weight=1.5 | 0.8180 | 0.8167 | 0.8199 | nan |  |
| 4 | lgb FINAL 3-seed avg | 0.8195 | 0.8197 | 0.8193 | 0.0080 | {"learning_rate": 0.03, "n_estimators": 200, "num_leaves": 4, "min_child_samples": 40, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "scale_pos_weight": 1.15} |
| 4 | xgb search best (spw=1), 10 cands | 0.8190 | 0.8150 | 0.8250 | nan | {"learning_rate": 0.03, "n_estimators": 200, "max_depth": 4, "min_child_weight": 10, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0} |
| 4 | xgb scale_pos_weight=0.7 | 0.8046 | 0.7918 | 0.8240 | nan |  |
| 4 | xgb scale_pos_weight=0.85 | 0.8141 | 0.8070 | 0.8247 | nan |  |
| 4 | xgb scale_pos_weight=1.15 | 0.8194 | 0.8162 | 0.8241 | nan |  |
| 4 | xgb scale_pos_weight=1.3 | 0.8199 | 0.8169 | 0.8245 | nan |  |
| 4 | xgb scale_pos_weight=1.5 | 0.8199 | 0.8169 | 0.8244 | nan |  |
| 4 | xgb FINAL 3-seed avg | 0.8192 | 0.8163 | 0.8236 | 0.0039 | {"learning_rate": 0.03, "n_estimators": 200, "max_depth": 4, "min_child_weight": 10, "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 5.0, "scale_pos_weight": 1.3} |
| 4 | cat search best (spw=1), 10 cands | 0.8179 | 0.8153 | 0.8220 | nan | {"learning_rate": 0.03, "iterations": 300, "depth": 3, "l2_leaf_reg": 3, "rsm": 1.0} |
| 4 | cat scale_pos_weight=0.7 | 0.7981 | 0.7831 | 0.8207 | nan |  |
| 4 | cat scale_pos_weight=0.85 | 0.8132 | 0.8073 | 0.8221 | nan |  |
| 4 | cat scale_pos_weight=1.15 | 0.8193 | 0.8174 | 0.8221 | nan |  |
| 4 | cat scale_pos_weight=1.3 | 0.8198 | 0.8184 | 0.8218 | nan |  |
| 4 | cat scale_pos_weight=1.5 | 0.8186 | 0.8167 | 0.8215 | nan |  |
| 4 | cat FINAL 3-seed avg | 0.8198 | 0.8193 | 0.8205 | 0.0067 | {"learning_rate": 0.03, "iterations": 300, "depth": 3, "l2_leaf_reg": 3, "rsm": 1.0, "scale_pos_weight": 1.3} |
| 5 | prob-avg blend {'lgb': 0.33, 'xgb': 0.33, 'cat': 0.33} | 0.8213 | 0.8197 | 0.8236 | nan | equal (grid gain within noise) |
| 4 | lr search best (spw=1), 10 cands | 0.8145 | 0.8136 | 0.8157 | nan | {"C": 0.3, "n_knots": 12} |
| 4 | lr scale_pos_weight=0.7 | 0.8076 | 0.8021 | 0.8158 | nan |  |
| 4 | lr scale_pos_weight=0.85 | 0.8121 | 0.8097 | 0.8157 | nan |  |
| 4 | lr scale_pos_weight=1.15 | 0.8141 | 0.8132 | 0.8156 | nan |  |
| 4 | lr scale_pos_weight=1.3 | 0.8157 | 0.8158 | 0.8155 | nan |  |
| 4 | lr scale_pos_weight=1.5 | 0.8157 | 0.8160 | 0.8153 | nan |  |
| 4 | lr FINAL 3-seed avg | 0.8145 | 0.8144 | 0.8147 | 0.0065 | {"C": 0.3, "n_knots": 12, "scale_pos_weight": 1.5} |
| 5 | blend trees-equal + spline LR (all 4 equal) | 0.8213 | 0.8206 | 0.8225 | - | LR corr 0.93-0.95 w/ trees but weaker; no gain over trees-equal 0.8213. NOT adopted |
| 5 | blend trees 0.8 + LR 0.2 / 0.6+0.4 / 0.5+0.5 | 0.8207 / 0.8193 / 0.8185 | | | - | more LR weight = worse. NOT adopted |
| 5 | full-train refit (100% train, same params/rounds, 3 seeds) of lgb/xgb/cat + equal blend | 0.8213 (CV of same recipe) | | | - | test preds only, no holdout; final picks: sub_cat_full / sub_blend_full |
| 5 | tuned lgb/xgb/cat (3-model mean) + elevation/slope | 0.8193 | | | - | vs 0.8197 current; no gain |
| 5 | + lat/lon | 0.8195 | | | - | no gain |
| 5 | + lat/lon/elevation/slope | 0.8190 | | | - | no gain |
| 5 | + all 17 climate cols (shallow tuned models) | 0.8178 | | | - | still hurts (xgb -0.005) |
| 5 | + all climate + geo | 0.8175 | | | - | hurts. Phase 3 rejection holds under tuned models |
