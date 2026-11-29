"""Ryan's hourly (within-day) XGBoost: at each hour, the chance that the day's final max lands in each bracket.

At hour h, HKO's running max since midnight is r, and the final max can only be >= r. The classifier predicts
d = floor(final max) - floor(r), classes 0..8 (8 = "8 or more"); bracket probability = P(d) for bracket floor(r)+d.
Predicted final max = floor(r) + E[d] + 0.5. A daily XGBoost prior (trained 2010-2019) is one of the inputs.

Split by whole days: train 1 Jul 2020 - 30 Jun 2026 | validation (tuning) Jul-Aug 2026 | test from 1 Sep 2026.
Benchmarks on the same test hours: "per-hour average" (the average outcome d for that hour of day) and
"running max" (predict floor(r) + 0.5, i.e. the max has already happened).

Inputs : data/hourly/hourly_frame.csv, data/hourly/daily_table.csv (hourly HKO observations from the data.gov.hk
         archive, scraped with data_pipeline/hko_hourly_scraper.py), xgb_features.py (feature definitions)
Outputs (out/hourly/): hourly_bracket_predictions.csv, hourly_temperature.csv, hourly_metrics.csv,
         hourly_rmse_by_hour.csv, hourly_tuning_log.csv, hourly_feature_importance.csv, hourly_settings.json
"""
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

import xgb_common as C

DATA = C.HOURLY_TABLES
TRAIN_END, TEST_START, PRIOR_END = "2026-06-30", "2026-09-01", "2019-12-31"


def load_features_module():
    path = os.path.join(C.XGB_HOURLY_DIR, "xgb_features.py")
    C.ensure_files(path)
    sys.path.insert(0, C.XGB_HOURLY_DIR)
    import xgb_features
    return xgb_features


def mlogloss(P, y):
    return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))))


def fit_classifier(F, df, params, n_trees, K, eval_df=None):
    X, y, w = df[F.HOURLY_FEATURES], df.y.to_numpy(), np.ones(len(df))
    missing = sorted(set(range(K)) - set(y))          # every class must appear: add tiny-weight dummy rows
    if missing:
        X = pd.concat([X, X.iloc[[0] * len(missing)]]); y = np.r_[y, missing]; w = np.r_[w, [1e-6] * len(missing)]
    m = XGBClassifier(objective="multi:softprob", num_class=K, n_estimators=n_trees, tree_method="hist", eval_metric="mlogloss",
                      subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, **params)
    if eval_df is not None:
        m.set_params(early_stopping_rounds=50)
        m.fit(X, y, sample_weight=w, eval_set=[(eval_df[F.HOURLY_FEATURES], eval_df.y)], verbose=False)
    else:
        m.fit(X, y, sample_weight=w, verbose=False)
    return m


def main():
    t0 = time.time()
    hf, dt = os.path.join(DATA, "hourly_frame.csv"), os.path.join(DATA, "daily_table.csv")
    if not (os.path.isfile(hf) and os.path.isfile(dt)):
        sys.exit(f"Hourly tables not found in {DATA}.")
    F = load_features_module(); K = F.CAP + 1
    hourly = pd.read_csv(hf, index_col=0, parse_dates=[0]); hourly["date"] = pd.to_datetime(hourly["date"])
    daily = pd.read_csv(dt, index_col=0, parse_dates=[0]); daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()))

    # daily prior: 2010-2019 only, so it never sees the hourly training/test days
    P0 = F.prior_features(daily)
    rows = P0.index[(P0.index.year >= 2010) & (P0.index <= PRIOR_END)]
    ok = P0.loc[rows].notna().all(axis=1) & daily.loc[rows, "max_temp_c"].notna()
    prior = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, random_state=42, n_jobs=-1).fit(P0.loc[rows][ok], daily.loc[rows, "max_temp_c"][ok])
    prior_mu = pd.Series(prior.predict(P0), index=P0.index)

    D = F.assemble(hourly, F.yesterday_features(daily), prior_mu).dropna(subset=["temp", "rmax", "final_max"])
    D["d_raw"] = np.floor(D.final_max) - np.floor(D.rmax)
    D = D[D.d_raw >= 0].copy(); D["y"] = D.d_raw.clip(upper=F.CAP).astype(int)
    tr = D[D.date <= TRAIN_END]; va = D[(D.date > TRAIN_END) & (D.date < TEST_START)]
    te = D[D.date >= TEST_START].reset_index(drop=True)
    print(f"hourly rows: train {len(tr):,} ({tr.date.nunique()} days) | validation {len(va):,} ({va.date.nunique()}) | "
          f"test {len(te):,} ({te.date.nunique()} days, {te.date.min():%Y-%m-%d} .. {te.date.max():%Y-%m-%d})")

    log = []
    for depth, lr, mcw in itertools.product([3, 5, 7], [0.1], [10]):
        p = dict(max_depth=depth, learning_rate=lr, min_child_weight=mcw, reg_lambda=1.0)
        m = fit_classifier(F, tr, p, 1500, K, eval_df=va)
        log.append({**p, "best_trees": int(m.best_iteration) + 1,
                    "val_logloss": mlogloss(m.predict_proba(va[F.HOURLY_FEATURES]), va.y.to_numpy())})
    log = pd.DataFrame(log).sort_values("val_logloss").reset_index(drop=True); log["chosen"] = ["CHOSEN"] + [""] * (len(log) - 1)
    b = log.iloc[0]
    params = dict(max_depth=int(b.max_depth), learning_rate=float(b.learning_rate), min_child_weight=float(b.min_child_weight), reg_lambda=1.0)
    trva = pd.concat([tr, va])
    model = fit_classifier(F, trva, params, int(b.best_trees), K)

    P = model.predict_proba(te[F.HOURLY_FEATURES]); y = te.y.to_numpy()
    tab = pd.crosstab(trva.hour, trva.y).reindex(index=range(24), columns=range(K), fill_value=0) + 0.5
    Pc = (tab.T / tab.sum(axis=1)).T.loc[te.hour].to_numpy()
    te["pred_final_max"] = np.floor(te.rmax) + (P * np.arange(K)).sum(1) + 0.5
    te["per_hour_avg_max"] = np.floor(te.rmax) + (Pc * np.arange(K)).sum(1) + 0.5
    te["running_max_pred"] = np.floor(te.rmax) + 0.5
    te["bracket_hit"] = (P.argmax(1) == y).astype(int)

    metrics = [("log_loss", "xgb_hourly", mlogloss(P, y)), ("log_loss", "per_hour_average", mlogloss(Pc, y)),
               ("bracket_hit_rate", "xgb_hourly", float(te.bracket_hit.mean())),
               ("bracket_hit_rate", "per_hour_average", float((Pc.argmax(1) == y).mean()))]
    for k, name in [("pred_final_max", "xgb_hourly"), ("per_hour_avg_max", "per_hour_average"), ("running_max_pred", "running_max")]:
        mt = C.point_metrics(te[k], te.final_max)
        metrics += [("temperature_RMSE", name, mt["RMSE"]), ("temperature_SSE", name, mt["SSE"]), ("temperature_MAE", name, mt["MAE"])]
    metrics = pd.DataFrame(metrics, columns=["metric", "model", "value"])
    by_hour = te.groupby("hour").apply(lambda g: pd.Series({
        "rows": len(g), "xgb_rmse": C.rmse(g.pred_final_max, g.final_max), "per_hour_avg_rmse": C.rmse(g.per_hour_avg_max, g.final_max),
        "running_max_rmse": C.rmse(g.running_max_pred, g.final_max),
        "xgb_logloss": mlogloss(P[g.index], y[g.index]), "per_hour_avg_logloss": mlogloss(Pc[g.index], y[g.index])}))

    mk = C.load_markets(); out = []
    for i, r in te.iterrows():
        br = mk[mk.obs_date == r.date]
        if br.empty:
            continue
        for bk, p in F.bracket_probs(P[i], r.rmax, br[["bracket", "lo", "hi"]]).items():
            out.append(dict(date=r.date.date(), hour=int(r.hour), time_hkt=r.time, running_max=r.rmax, bracket=bk,
                            model_p=round(float(p), 5), actual_max=r.final_max))
    gain = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(F.HOURLY_FEATURES).fillna(0)

    os.makedirs(C.HOURLY_OUT, exist_ok=True)
    pd.DataFrame(out).to_csv(os.path.join(C.HOURLY_OUT, "hourly_bracket_predictions.csv"), index=False)
    te[["date", "hour", "time", "temp", "rmax", "prior_mu", "pred_final_max", "per_hour_avg_max", "running_max_pred", "final_max"]].round(3) \
        .to_csv(os.path.join(C.HOURLY_OUT, "hourly_temperature.csv"), index=False)
    metrics.round(4).to_csv(os.path.join(C.HOURLY_OUT, "hourly_metrics.csv"), index=False)
    by_hour.round(4).to_csv(os.path.join(C.HOURLY_OUT, "hourly_rmse_by_hour.csv"))
    log.round(4).to_csv(os.path.join(C.HOURLY_OUT, "hourly_tuning_log.csv"), index=False)
    (gain / gain.sum()).sort_values(ascending=False).rename("gain_share").rename_axis("feature").round(4).to_csv(
        os.path.join(C.HOURLY_OUT, "hourly_feature_importance.csv"))
    json.dump(dict(prior_end=PRIOR_END, train_end=TRAIN_END, test_start=TEST_START, params=params, trees=int(b.best_trees),
                   train_days=int(tr.date.nunique()), val_days=int(va.date.nunique()), test_days=int(te.date.nunique()),
                   test_rows=len(te)), open(os.path.join(C.HOURLY_OUT, "hourly_settings.json"), "w"), indent=1)
    print(metrics.round(3).to_string(index=False))
    print(f"saved {C.HOURLY_OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
