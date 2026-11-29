"""Shared paths and helpers for Ryan's XGBoost track (self-contained).

Split used by every day-ahead script: train 2010-2022 | validation 2023 (tuning) | test 2024-01-01 onward.
Hourly split: train 1 Jul 2020 - 30 Jun 2026 | validation Jul-Aug 2026 | test from 1 Sep 2026.
"""
import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore", message="obj.round has no effect")  # rounding CSV outputs that carry date columns

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(SCRIPT_DIR, "data")
TRAINING_SET = os.path.join(DATA, "hko_training_set.csv")                 # 34 lagged HKO features + target, 2010 ->
PM_MARKETS = os.path.join(DATA, "pm_markets_cleaned.csv")                 # Polymarket brackets + resolutions
PM_PRICE_10MIN = os.path.join(DATA, "pm_price_10min.csv")                 # data_pipeline/fetch_pm_10min.py
PM_PRICE_HOURLY = os.path.join(DATA, "pm_price_history_hourly_cleaned.csv")  # optional fallback (70-minute lag)
XGB_HOURLY_DIR = SCRIPT_DIR                                               # xgb_features.py lives here
HOURLY_TABLES = os.path.join(DATA, "hourly")                              # hourly_frame.csv, daily_table.csv
FLW_ARCHIVE = os.path.join(DATA, "flw_raw")                               # data_pipeline/fetch_flw.py output (not committed)
OUT = os.path.join(SCRIPT_DIR, "out")
DAILY_OUT, HKO_OUT = os.path.join(OUT, "daily"), os.path.join(OUT, "hko_upgrade")
HOURLY_OUT, BACKTEST_OUT = os.path.join(OUT, "hourly"), os.path.join(OUT, "backtest")
HKO_FORECAST_DAILY = os.path.join(HKO_OUT, "hko_forecast_daily.csv")
Y = "target_max_temp_c"
EXCLUDED_MARKET_DATES = {"2026-03-13", "2026-03-14", "2026-05-18", "2026-05-19"}
FEE, MIN_EDGE = 0.05, 0.05


def ensure_files(*paths):
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("Required input file(s) not found:\n" + "\n".join(missing))


def load_training_set():
    ensure_files(TRAINING_SET)
    data = pd.read_csv(TRAINING_SET, parse_dates=["date"]).dropna(subset=[Y]).reset_index(drop=True)
    features = [c for c in data.columns if c not in ("date", Y)]
    yr = data.date.dt.year
    return data, features, data[yr <= 2022].copy(), data[yr == 2023].copy(), data[yr >= 2024].copy()


# ------------------------------------------------------------------ metrics
def rmse(p, a):
    p, a = np.asarray(p, float), np.asarray(a, float)
    return float(np.sqrt(np.mean((p - a) ** 2)))


def point_metrics(p, a):
    p, a = np.asarray(p, float), np.asarray(a, float)
    e = p - a
    return dict(n=len(e), SSE=float((e ** 2).sum()), RMSE=float(np.sqrt((e ** 2).mean())), MAE=float(np.abs(e).mean()),
                bias=float(e.mean()), bracket_hit=float((np.floor(p) == np.floor(a)).mean()))


def gauss_bracket_probs(mu, sigma, lo, hi):
    """P(max in [lo, hi)) for a Normal(mu, sigma) forecast; lo/hi may be +-inf."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.clip(norm.cdf((hi - mu) / sigma) - norm.cdf((lo - mu) / sigma), 0, 1)


def gauss_bracket_logloss(mu, sigma, actual):
    k = np.floor(np.asarray(actual, float))
    p = gauss_bracket_probs(np.asarray(mu, float), sigma, k, k + 1)
    return float(-np.mean(np.log(np.clip(p, 1e-6, 1))))


# ------------------------------------------------------------------ Polymarket
def load_markets():
    ensure_files(PM_MARKETS)
    mk = pd.read_csv(PM_MARKETS, parse_dates=["obs_date"])
    mk = mk[~mk.event_slug.str.startswith("arch-") & ~mk.obs_date.dt.strftime("%Y-%m-%d").isin(EXCLUDED_MARKET_DATES)].copy()
    mk["lo"] = pd.to_numeric(mk.bracket_low, errors="coerce").fillna(-np.inf)
    mk["hi"] = pd.to_numeric(mk.bracket_high, errors="coerce").fillna(np.inf)
    return mk


def load_prices():
    """10-minute prices if present (decision lag 10 min), else hourly prices with a 70-minute lag."""
    if os.path.isfile(PM_PRICE_10MIN):
        p = pd.read_csv(PM_PRICE_10MIN, parse_dates=["obs_date", "time_hkt"])
        return p.rename(columns={"obs_date": "date"}), 10, "10-minute"
    ensure_files(PM_PRICE_HOURLY)
    p = pd.read_csv(PM_PRICE_HOURLY, parse_dates=["obs_date", "time_hkt"])
    return p.rename(columns={"obs_date": "date"}), 70, "hourly (70-minute lag)"


def daily_bracket_probabilities(predictions, markets, column, sigma):
    """One row per market date x bracket: Normal(forecast, sigma) probability, renormalised over the market's brackets.
    Decision time = 00:00 of the day (the backtest adds the price lag)."""
    rows, f = [], predictions.set_index("date")[column].dropna()
    for d, br in markets[markets.obs_date.isin(f.index)].groupby("obs_date"):
        p = gauss_bracket_probs(float(f.loc[d]), sigma, br.lo.to_numpy(), br.hi.to_numpy())
        if p.sum() <= 0:
            raise ValueError(f"bracket probabilities sum to zero on {d:%Y-%m-%d}")
        p = p / p.sum()
        rows += [dict(date=d, hour=0, time_hkt=d, bracket=b, model_p=float(x)) for b, x in zip(br.bracket, p)]
    return pd.DataFrame(rows)


def backtest(pred, prices, markets, lag_minutes, label, seed=0):
    """pred: date, hour, time_hkt, bracket, model_p. Price = last price at or before time_hkt + lag.
    Bet Yes/No when edge > MIN_EDGE after fee = 0.05*p*(1-p); each date x bracket x side counted once (first signal);
    95% range by bootstrap over days. Returns (all qualifying quotes, first-signal trades, summary dict)."""
    win = markets[markets.resolved_yes == 1][["obs_date", "bracket"]].rename(columns={"obs_date": "date", "bracket": "winner"})
    p = pred.copy()
    p["cut"] = p.time_hkt + pd.Timedelta(minutes=lag_minutes)
    q = pd.merge_asof(p.sort_values("cut"), prices.sort_values("time_hkt")[["date", "bracket", "time_hkt", "yes_price"]]
                      .rename(columns={"time_hkt": "price_time"}), left_on="cut", right_on="price_time",
                      by=["date", "bracket"], direction="backward")
    q = q.merge(win, on="date", how="inner").dropna(subset=["yes_price"])
    q["won"] = (q.bracket == q.winner).astype(int)
    t = q[(q.yes_price >= 0.01) & (q.yes_price <= 0.99)].copy()
    t["fee"] = FEE * t.yes_price * (1 - t.yes_price)
    t["edge_yes"] = t.model_p - t.yes_price - t.fee
    t["edge_no"] = (1 - t.model_p) - (1 - t.yes_price) - t.fee
    yes = t[t.edge_yes > MIN_EDGE].assign(side="YES", price=lambda x: x.yes_price, edge=lambda x: x.edge_yes,
                                          pnl=lambda x: x.won - x.yes_price - x.fee)
    no = t[(t.edge_no > MIN_EDGE) & ~(t.edge_yes > MIN_EDGE)].assign(
        side="NO", price=lambda x: 1 - x.yes_price, edge=lambda x: x.edge_no, pnl=lambda x: (1 - x.won) - (1 - x.yes_price) - x.fee)
    cols = ["date", "hour", "bracket", "side", "price", "model_p", "fee", "edge", "won", "pnl"]
    trades = pd.concat([yes, no])[cols].sort_values(["date", "hour", "bracket"])
    first = trades.sort_values("hour", kind="stable").drop_duplicates(["date", "bracket", "side"]).sort_values(["date", "hour", "bracket"])
    per_day = first.groupby("date").pnl.sum().reindex(sorted(q.date.unique()), fill_value=0.0)
    rng = np.random.default_rng(seed)
    boot = [per_day.iloc[rng.integers(0, len(per_day), len(per_day))].sum() for _ in range(5000)] if len(per_day) else [0.0]
    s = dict(model=label, days=int(q.date.nunique()), all_quote_trades=len(trades), first_signal_trades=len(first),
             yes=int((first.side == "YES").sum()), no=int((first.side == "NO").sum()), first_signal_pnl=float(first.pnl.sum()),
             pnl_per_trade=float(first.pnl.mean()) if len(first) else np.nan, win_rate=float((first.pnl > 0).mean()) if len(first) else np.nan,
             pnl_95_low=float(np.percentile(boot, 2.5)), pnl_95_high=float(np.percentile(boot, 97.5)),
             expected_edge=float(first.edge.mean()) if len(first) else np.nan)
    return trades.assign(model=label), first.assign(model=label), s


# ------------------------------------------------------------------ HKO forecast bulletins
MONTHS = {m: i for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], 1)}


def parse_bulletin(xml):
    """HKO Local Weather Forecast RSS -> dict(issued, target, fmax). fmax is NaN when the bulletin states no maximum."""
    t = re.search(r"Bulletin updated at (\d\d):(\d\d) HKT (\d\d)/(\d\d)/(\d{4})", xml)
    if not t:
        return None
    issued = pd.Timestamp(int(t[5]), int(t[4]), int(t[3]), int(t[1]), int(t[2]))
    m = re.search(r"CDATA\[(.*?)\]\]", xml, re.S)
    body = re.sub(r"\s+", " ", re.sub(r"<br\s*/?>", " | ", m[1] if m else ""))
    sec = re.search(r"(?:Weather )?[Ff]orecast for ([^:|]+?):\s*\|(.*?)(?:\| \||Outlook|$)", body)
    if not sec:
        return dict(issued=issued, target=pd.NaT, fmax=np.nan)
    head, text = sec[1].strip(), sec[2]
    d = re.search(r"\((?:\w+), (\d+) (\w{3}) (\d{4})\)", head)
    if d:
        target = pd.Timestamp(int(d[3]), MONTHS[d[2]], int(d[1]))
    elif "tomorrow" in head.lower():
        target = issued.normalize() + pd.Timedelta(days=1)
    else:
        target = issued.normalize()
    v = np.nan
    m = re.search(r"maximum temperatures?\D{0,45}?(\d+)(?: to (\d+))? degrees", text)
    if m:
        v = (int(m[1]) + int(m[2])) / 2 if m[2] else int(m[1])
    else:
        m = re.search(r"[Tt]emperatures? (?:will )?rang(?:e|ing) (?:between|from) (\d+) (?:and|to) (\d+) degrees", text)
        if m:
            v = int(m[2])
        else:
            m = re.search(r"[Tt]emperatures? will (?:linger|stay|hover|remain) (?:at )?(?:around |about |near )?(\d+) degrees (?:during the day|at first)", text)
            if m:
                v = int(m[1])
    return dict(issued=issued, target=target, fmax=v)
