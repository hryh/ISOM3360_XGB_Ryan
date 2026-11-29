"""Upgrade: HKO's official forecast as an input to the day-ahead XGBoost.

The forecast archive starts in January 2020, so two training options are compared on the 2023 validation year:
  (a) 2010-2022 with the forecast missing before 2020 (XGBoost learns a default branch for missing values)
  (b) 2020-2022 only, where every row has a forecast.
Inputs: the 34 weather features + hko_fcst + (hko_fcst - yesterday's max). Requires out/hko_upgrade/hko_forecast_daily.csv.

Outputs (out/hko_upgrade/): hko_test_predictions.csv, hko_tuning_log.csv, hko_leaderboard.csv,
hko_vs_hko_alone_by_year.csv, hko_feature_importance.csv, hko_final_settings.csv
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import xgb_common as C

GRID = [dict(max_depth=d, learning_rate=lr, min_child_weight=m)
        for d, lr, m in itertools.product([2, 3, 4, 6], [0.03, 0.1], [1, 5, 20])]


def xgb(**p):
    return XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, **p)


def main():
    t0 = time.time()
    C.ensure_files(C.HKO_FORECAST_DAILY)
    data, F, tr, va, te = C.load_training_set()
    fc = pd.read_csv(C.HKO_FORECAST_DAILY, parse_dates=["date"]).set_index("date").hko_fcst
    for d in (tr, va, te):
        d["hko_fcst"] = fc.reindex(d.date).to_numpy()
        d["hko_minus_lag1"] = d.hko_fcst - d.maxT_lag1
    FX = F + ["hko_fcst", "hko_minus_lag1"]
    trva = pd.concat([tr, va])
    coverage = pd.DataFrame({"period": ["train 2010-2022", "  of which 2020-2022", "validation 2023", "test 2024+"],
                             "days": [len(tr), int((tr.date.dt.year >= 2020).sum()), len(va), len(te)],
                             "with_hko_forecast": [int(tr.hko_fcst.notna().sum()), int(tr[tr.date.dt.year >= 2020].hko_fcst.notna().sum()),
                                                   int(va.hko_fcst.notna().sum()), int(te.hko_fcst.notna().sum())]})
    print(coverage.to_string(index=False))

    log = []
    for variant, trn in [("2010+ (forecast missing before 2020)", tr), ("2020+ only", tr[tr.date.dt.year >= 2020])]:
        for p in GRID:
            m = xgb(n_estimators=3000, early_stopping_rounds=100, **p).fit(trn[FX], trn[C.Y], eval_set=[(va[FX], va[C.Y])], verbose=False)
            log.append(dict(variant=variant, **p, n_estimators=int(m.best_iteration) + 1,
                            train_rmse=C.rmse(m.predict(trn[FX]), trn[C.Y]), val_rmse=C.rmse(m.predict(va[FX]), va[C.Y]), chosen=""))
    log = pd.DataFrame(log)
    bi = log.val_rmse.idxmin(); log.loc[bi, "chosen"] = "CHOSEN"; b = log.loc[bi]
    p = dict(max_depth=int(b.max_depth), learning_rate=float(b.learning_rate), min_child_weight=float(b.min_child_weight), n_estimators=int(b.n_estimators))
    only2020 = b.variant.startswith("2020")
    trn = tr[tr.date.dt.year >= 2020] if only2020 else tr
    trvan = trva[trva.date.dt.year >= 2020] if only2020 else trva
    sigma = float(np.std(xgb(**p).fit(trn[FX], trn[C.Y]).predict(va[FX]) - va[C.Y]))
    fin = xgb(**p).fit(trvan[FX], trvan[C.Y])

    daily = pd.read_csv(os.path.join(C.DAILY_OUT, "daily_test_predictions.csv"), parse_dates=["date"]) \
        if os.path.isfile(os.path.join(C.DAILY_OUT, "daily_test_predictions.csv")) else None
    test = pd.DataFrame({"date": te.date.values, "actual": te[C.Y].values, "xgb_hko": fin.predict(te[FX]), "hko_fcst": te.hko_fcst.values})
    if daily is not None:
        test = test.merge(daily[["date", "xgb_tuned"]], on="date", how="left")

    rows = [dict(model="xgb_hko", subset="all test days", **C.point_metrics(test.xgb_hko, test.actual),
                 bracket_logloss=C.gauss_bracket_logloss(test.xgb_hko, sigma, test.actual))]
    s = test.dropna(subset=["hko_fcst"])
    for k in ["xgb_hko", "hko_fcst"] + (["xgb_tuned"] if "xgb_tuned" in s else []):
        rows.append(dict(model=k, subset="days with an HKO forecast", **C.point_metrics(s[k], s.actual)))
    lb = pd.DataFrame(rows)
    by_year = s.groupby(s.date.dt.year).apply(lambda g: pd.Series({
        "days": len(g), "hko_rmse": C.rmse(g.hko_fcst, g.actual), "xgb_hko_rmse": C.rmse(g.xgb_hko, g.actual),
        "hko_bias": float((g.hko_fcst - g.actual).mean()), "xgb_hko_bias": float((g.xgb_hko - g.actual).mean())})).rename_axis("year")
    gain = pd.Series(fin.get_booster().get_score(importance_type="gain")).reindex(FX).fillna(0)

    os.makedirs(C.HKO_OUT, exist_ok=True)
    test.assign(date=test.date.dt.date).round(4).to_csv(os.path.join(C.HKO_OUT, "hko_test_predictions.csv"), index=False)
    log.round(4).to_csv(os.path.join(C.HKO_OUT, "hko_tuning_log.csv"), index=False)
    lb.round(4).to_csv(os.path.join(C.HKO_OUT, "hko_leaderboard.csv"), index=False)
    by_year.round(4).to_csv(os.path.join(C.HKO_OUT, "hko_vs_hko_alone_by_year.csv"))
    coverage.to_csv(os.path.join(C.HKO_OUT, "hko_coverage.csv"), index=False)
    (gain / gain.sum()).sort_values(ascending=False).rename("gain_share").rename_axis("feature").round(4).to_csv(
        os.path.join(C.HKO_OUT, "hko_feature_importance.csv"))
    pd.DataFrame([dict(version="xgb_hko", variant=b.variant, params=str(p), sigma=sigma)]).to_csv(
        os.path.join(C.HKO_OUT, "hko_final_settings.csv"), index=False)
    print(f"chosen: {b.variant}, {p}, validation RMSE {b.val_rmse:.3f}")
    print(lb.round(3).to_string(index=False)); print(by_year.round(3).to_string())
    print(f"saved {C.HKO_OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
