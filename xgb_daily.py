"""Ryan's day-ahead XGBoost: original settings vs settings tuned on 2023, plus persistence and climatology benchmarks.

Outputs (out/daily/): daily_test_predictions.csv, daily_val_predictions.csv, daily_tuning_log.csv,
daily_leaderboard.csv, daily_final_settings.csv, daily_feature_importance.csv
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

import xgb_common as C

ORIGINAL = dict(n_estimators=400, learning_rate=0.05, max_depth=4, min_child_weight=5)   # the progress-report XGBoost prior
GRID = [dict(max_depth=d, learning_rate=lr, min_child_weight=m)
        for d, lr, m in itertools.product([2, 3, 4, 6], [0.03, 0.1], [1, 5, 20])]


def xgb(**p):
    return XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, **p)


def climatology(train, dates):
    doy = lambda d: d.dt.dayofyear.clip(upper=365)
    c = train.groupby(doy(train.date))[C.Y].mean().reindex(range(1, 366)).interpolate(limit_direction="both")
    c = pd.concat([c.iloc[-7:], c, c.iloc[:7]]).rolling(15, center=True).mean().iloc[7:-7]
    c.index = range(1, 366)
    return c.reindex(doy(dates)).to_numpy()


def main():
    t0 = time.time()
    data, F, tr, va, te = C.load_training_set()
    trva = pd.concat([tr, va])
    print(f"train {len(tr)} | validation {len(va)} | test {len(te)} days ({te.date.min():%Y-%m-%d} .. {te.date.max():%Y-%m-%d}) | {len(F)} inputs")

    # original settings (XGBoost handles the few missing inputs natively, so no imputation is needed)
    m0 = xgb(**ORIGINAL).fit(tr[F], tr[C.Y])
    log = [dict(version="original", **ORIGINAL, train_rmse=C.rmse(m0.predict(tr[F]), tr[C.Y]),
                val_rmse=C.rmse(m0.predict(va[F]), va[C.Y]), chosen="")]

    # tuning: every setting trained on 2010-2022, early-stopped and scored on 2023
    for p in GRID:
        m = xgb(n_estimators=3000, early_stopping_rounds=100, **p).fit(tr[F], tr[C.Y], eval_set=[(va[F], va[C.Y])], verbose=False)
        n = int(m.best_iteration) + 1
        m = xgb(n_estimators=n, **p).fit(tr[F], tr[C.Y])
        log.append(dict(version="tuning", **p, n_estimators=n, train_rmse=C.rmse(m.predict(tr[F]), tr[C.Y]),
                        val_rmse=C.rmse(m.predict(va[F]), va[C.Y]), chosen=""))
    log = pd.DataFrame(log)
    best_i = log[log.version == "tuning"].val_rmse.idxmin()
    log.loc[best_i, "chosen"] = "CHOSEN"
    best = {k: (int(log.loc[best_i, k]) if k in ("max_depth", "n_estimators") else float(log.loc[best_i, k]))
            for k in ("max_depth", "learning_rate", "min_child_weight", "n_estimators")}

    # validation residual SD -> width of the bracket-probability curve
    val = pd.DataFrame({"date": va.date.values, "actual": va[C.Y].values,
                        "xgb_original": m0.predict(va[F]), "xgb_tuned": xgb(**best).fit(tr[F], tr[C.Y]).predict(va[F]),
                        "persistence": va.maxT_lag1.values, "climatology": climatology(tr, va.date)})
    sigma = {k: float(np.std(val[k] - val.actual)) for k in ("xgb_original", "xgb_tuned", "persistence", "climatology")}

    # test: refit on 2010-2023, predict once
    fin = xgb(**best).fit(trva[F], trva[C.Y])
    test = pd.DataFrame({"date": te.date.values, "actual": te[C.Y].values,
                         "xgb_original": xgb(**ORIGINAL).fit(trva[F], trva[C.Y]).predict(te[F]),
                         "xgb_tuned": fin.predict(te[F]), "persistence": te.maxT_lag1.values,
                         "climatology": climatology(tr, te.date)})

    rows = []
    for k, ver in [("xgb_original", "original"), ("xgb_tuned", "tuned"), ("persistence", "benchmark"), ("climatology", "benchmark")]:
        m = C.point_metrics(test[k], test.actual)
        rows.append(dict(model=k, version=ver, **m, bracket_logloss=C.gauss_bracket_logloss(test[k], sigma[k], test.actual),
                         val_rmse=C.rmse(val[k], val.actual), sigma=sigma[k]))
    lb = pd.DataFrame(rows)
    gain = pd.Series(fin.get_booster().get_score(importance_type="gain")).reindex(F).fillna(0)

    os.makedirs(C.DAILY_OUT, exist_ok=True)
    test.assign(date=test.date.dt.date).round(4).to_csv(os.path.join(C.DAILY_OUT, "daily_test_predictions.csv"), index=False)
    val.assign(date=val.date.dt.date).round(4).to_csv(os.path.join(C.DAILY_OUT, "daily_val_predictions.csv"), index=False)
    log.round(4).to_csv(os.path.join(C.DAILY_OUT, "daily_tuning_log.csv"), index=False)
    lb.round(4).to_csv(os.path.join(C.DAILY_OUT, "daily_leaderboard.csv"), index=False)
    pd.DataFrame([dict(version="original", params=str(ORIGINAL), sigma=sigma["xgb_original"]),
                  dict(version="tuned", params=str(best), sigma=sigma["xgb_tuned"])]).to_csv(
        os.path.join(C.DAILY_OUT, "daily_final_settings.csv"), index=False)
    (gain / gain.sum()).sort_values(ascending=False).rename("gain_share").rename_axis("feature").round(4).to_csv(
        os.path.join(C.DAILY_OUT, "daily_feature_importance.csv"))
    print("tuned settings:", best)
    print(lb.round(3).to_string(index=False))
    print(f"saved {C.DAILY_OUT} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
