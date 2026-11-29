"""Trading backtest of Ryan's XGBoost models against Polymarket (no model uses market prices as an input).

Day-ahead models (original, tuned, +HKO forecast): Normal(forecast, sigma) bracket probabilities, sigma = 2023 validation
residual SD; decision at 00:00 HKT of the day, price = last trade at or before 00:10 (10-minute prices).
Hourly model: decision at each hour h, price at or before h:10 (the HKO reading for h:00 is published a few minutes later).
If only hourly prices exist, the lag becomes 70 minutes so the price is never earlier than the data used.
Rule: buy Yes (or No) when model probability - price - fee > 5c; fee = 0.05*p*(1-p); $1 per contract;
each date x bracket x side traded once (first signal); 95% range by bootstrap over days.

Outputs (out/backtest/): xgb_backtest_summary.csv, xgb_backtest_trades.csv, xgb_backtest_first_signal_trades.csv,
                         xgb_backtest_by_month.csv
"""
import os

import pandas as pd

import xgb_common as C


def daily_models():
    out, files = [], [(os.path.join(C.DAILY_OUT, "daily_test_predictions.csv"), os.path.join(C.DAILY_OUT, "daily_final_settings.csv"),
                       [("xgb_original", "original"), ("xgb_tuned", "tuned")]),
                      (os.path.join(C.HKO_OUT, "hko_test_predictions.csv"), os.path.join(C.HKO_OUT, "hko_final_settings.csv"),
                       [("xgb_hko", "xgb_hko")])]
    for pred_f, set_f, cols in files:
        if not os.path.isfile(pred_f):
            print("skip (not built yet):", pred_f); continue
        pred = pd.read_csv(pred_f, parse_dates=["date"]); sig = pd.read_csv(set_f).set_index("version").sigma
        out += [(f"day-ahead {col}", pred, col, float(sig[ver])) for col, ver in cols]
    return out


def main():
    markets = C.load_markets()
    prices, lag, kind = C.load_prices()
    print(f"prices: {kind}; markets {markets.obs_date.min():%Y-%m-%d} .. {markets.obs_date.max():%Y-%m-%d}")
    summaries, trades, firsts = [], [], []
    for label, pred, col, sigma in daily_models():
        probs = C.daily_bracket_probabilities(pred, markets, col, sigma)
        t, f, s = C.backtest(probs, prices, markets, lag, label)
        summaries.append({**s, "decision": "00:00 + %d min" % lag, "sigma": round(sigma, 4)}); trades.append(t); firsts.append(f)
    hp = os.path.join(C.HOURLY_OUT, "hourly_bracket_predictions.csv")
    if os.path.isfile(hp):
        h = pd.read_csv(hp, parse_dates=["date", "time_hkt"])
        h["time_hkt"] = h.date + pd.to_timedelta(h.hour, unit="h")          # decision at h:00, the reading's nominal time
        t, f, s = C.backtest(h, prices, markets, lag, "hourly xgb_hourly")
        summaries.append({**s, "decision": "h:00 + %d min" % lag, "sigma": None}); trades.append(t); firsts.append(f)
    else:
        print("skip (not built yet):", hp)
    os.makedirs(C.BACKTEST_OUT, exist_ok=True)
    S = pd.DataFrame(summaries); T = pd.concat(trades); Fs = pd.concat(firsts)
    S.round(4).to_csv(os.path.join(C.BACKTEST_OUT, "xgb_backtest_summary.csv"), index=False)
    T.round(5).to_csv(os.path.join(C.BACKTEST_OUT, "xgb_backtest_trades.csv"), index=False)
    Fs.round(5).to_csv(os.path.join(C.BACKTEST_OUT, "xgb_backtest_first_signal_trades.csv"), index=False)
    Fs.assign(month=pd.to_datetime(Fs.date).dt.strftime("%Y-%m")).groupby(["model", "month"]).agg(
        trades=("pnl", "size"), pnl=("pnl", "sum"), win_rate=("pnl", lambda x: (x > 0).mean())).round(4).to_csv(
        os.path.join(C.BACKTEST_OUT, "xgb_backtest_by_month.csv"))
    print(S[["model", "days", "first_signal_trades", "first_signal_pnl", "pnl_per_trade", "win_rate", "pnl_95_low", "pnl_95_high"]]
          .round(3).to_string(index=False))
    print("saved", C.BACKTEST_OUT)


if __name__ == "__main__":
    main()
