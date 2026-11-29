# ISOM 3360: XGBoost track (Ryan)

This repo holds Ryan's part of the ISOM 3360 group project: predicting the Hong Kong Observatory's daily maximum temperature, then comparing and trading the forecasts against Polymarket's "Highest temperature in Hong Kong" 1 °C brackets. The team repo holds the other members' models; this track uses the same split, data and scoring as Chris's RF track, so the numbers can be compared side by side.

Everything runs from the files checked in here. No downloads are needed to reproduce the results.

## 60-second fast track

From the repository root, with the environment activated (see Environment), run the models against the checked-in data:

```bash
python xgb_daily.py
python xgb_hko_upgrade.py
python xgb_hourly.py
python xgb_backtest.py
```

The scripts print model scores and buy/sell P&L and write CSV evidence under `out/`. Together they take about a minute and need no network access.

## Environment

Python 3.12 is the tested runtime. From the repository root:

```bash
python -m venv .venv
```

Activate the environment for your shell:

```text
PowerShell: .\.venv\Scripts\Activate.ps1
macOS/Linux: source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

The `.venv` is local and ignored by Git.

## Transparent replication guide: Steps 1–8

Run commands from the repository root. Steps 2–4 refresh the raw data and need network access. Their outputs are already checked in, so you can skip straight to Step 5.

### Step 1: Set up Python

Create and activate `.venv` and install `requirements.txt` using the commands above.

### Step 2: Scrape hourly HKO observations (optional, network)

```bash
python data_pipeline/hko_hourly_scraper.py 2020-07-01 2026-11-04 data/hourly/archive
```

This downloads HKO's regional-weather CSV snapshots from the data.gov.hk historical archive and keeps the first snapshot in each clock hour for every station. The archive is large and excluded from Git. The checked-in `data/hourly/hourly_frame.csv` and `data/hourly/daily_table.csv` were built from this output with the team repo's `xgb_build_hourly_dataset.py`.

### Step 3: Refresh Polymarket 10-minute prices (optional, network)

```bash
python data_pipeline/fetch_pm_10min.py data/pm_markets_cleaned.csv data/pm_price_10min.csv
```

This pulls the 10-minute Yes price history for every bracket from Polymarket's CLOB (`prices-history`, fidelity 10). `pm_markets_cleaned.csv` holds the bracket definitions and resolutions, from the team repo's `clean_pm_data.py`.

### Step 4: Rebuild HKO's daily forecast series (optional, network)

```bash
python data_pipeline/fetch_flw.py 20200101 20261123 data/flw_raw
python xgb_hko_forecast.py
```

This downloads the hourly snapshots of HKO's Local Weather Forecast bulletin (60,118 files, not committed). It keeps, for each date, the latest stated maximum issued before midnight, so the forecast is known by the end of day t−1. The output is `out/hko_upgrade/hko_forecast_daily.csv` (2,470 days), which is checked in.

### Step 5: Run the day-ahead XGBoost (original vs tuned)

```bash
python xgb_daily.py
```

The split is train 2010–2022, validation 2023 and test 2024-01-01 → 2026-11-25 (1,060 days).

- **Inputs:** the 34 lagged weather features in `data/hko_training_set.csv`, all known by the end of day t−1. XGBoost handles the few missing values itself, so nothing is imputed.
- **Original settings:** the progress-report settings (400 trees, learning rate 0.05, depth 4, min child weight 5).
- **Tuned settings:** chosen from 24 settings (depth {2,3,4,6} × learning rate {0.03,0.1} × min child weight {1,5,20}). Each is trained on 2010–2022 and early-stopped on 2023, and the lowest 2023 RMSE wins.
- **Test:** the chosen model is refit on 2010–2023 and predicts the test period once.
- **Baselines:** persistence (yesterday's max) and a 15-day-smoothed climatology, scored on the same days.
- **Bracket probabilities:** Normal(prediction, σ), where σ is the 2023 residual SD.

Evidence is saved to `out/daily/`: test and validation predictions, tuning log, leaderboard, final settings and feature importance.

### Step 6: Run the HKO-forecast upgrade

```bash
python xgb_hko_upgrade.py
```

This adds HKO's forecast, and that forecast minus yesterday's max, to the 34 inputs. The forecast archive starts in 2020, so two training options are tuned on 2023: 2010+ (forecast missing before 2020) and 2020+ only. The 2020+ version wins. The script also scores HKO's forecast alone, and its bias by year, on the same test days. Evidence is saved to `out/hko_upgrade/`.

### Step 7: Run the hourly XGBoost

```bash
python xgb_hourly.py
```

At hour h, the final max can only be at or above the running max r. The classifier predicts d = floor(final max) − floor(r) in 9 classes; each bracket's probability is P(d) for bracket floor(r) + d, and the predicted max is floor(r) + E[d] + 0.5.

- **Prior input:** a daily XGBoost prior trained on 2010–2019 only, so it never sees the hourly training or test days.
- **Split:** train 1 Jul 2020 → 30 Jun 2026, validation Jul–Aug 2026, test 1 Sep → 4 Nov 2026.
- **Baselines:** the per-hour average outcome, and "the max has already happened" (the running max).

Evidence is saved to `out/hourly/`: bracket predictions, temperature predictions, metrics, RMSE by hour, tuning log, feature importance and settings.

### Step 8: Run the Polymarket backtest and unit tests

```bash
python xgb_backtest.py
python -m unittest test_xgb_backtest.py -v
```

- **Rule:** buy Yes or No when model probability − price − fee > 5c, with fee 0.05·p·(1−p) and $1 per contract.
- **Timing:** day-ahead models use the latest 10-minute price at or before 00:10 on the day. The hourly model uses the price at or before h:10, after the h:00 reading is published. Without the 10-minute file, prices fall back to hourly ones with a 70-minute lag.
- **Counting:** each date × bracket × side is traded once (first signal). The 95% range is a bootstrap over days.
- **Inputs:** no model uses market prices.

The ledger, first-signal trades, monthly P&L and summary are saved to `out/backtest/`. The 7 unit tests check:

- bracket probabilities sum to 1;
- the open-ended brackets take the tails;
- the price used is never later than the cutoff;
- each bracket side counts once;
- the 10-minute price file takes precedence;
- the bulletin parser reads the stated maximum;
- every committed HKO forecast was issued before its day.

## Evidence map

| Evidence | Purpose | Location |
| --- | --- | --- |
| Shared helpers | Paths, metrics, bracket probabilities, backtest engine, bulletin parser | `xgb_common.py` |
| Day-ahead XGBoost | Original vs tuned, plus persistence and climatology | `xgb_daily.py` → `out/daily/` |
| HKO-forecast upgrade | Forecast series and XGBoost + HKO | `xgb_hko_forecast.py`, `xgb_hko_upgrade.py` → `out/hko_upgrade/` |
| Hourly XGBoost | Within-day bracket classifier and its features | `xgb_hourly.py`, `xgb_features.py` → `out/hourly/` |
| Backtest | Trades, first signals, monthly P&L, summary | `xgb_backtest.py` → `out/backtest/` |
| Tests | Timing and probability checks | `test_xgb_backtest.py` |
| Data collection | Hourly HKO, HKO bulletins, Polymarket prices | `data_pipeline/` |
| Input data | Training set, markets, prices, hourly tables | `data/` |

All scripts derive paths from `__file__`, so they run from any working directory.

## Ryan XGBoost results from this checkout

Day-ahead, 1,060 test days. P&L is per $1 contract over the 233 market days (16 Mar → 14 Nov 2026).

| Run | RMSE (°C) | MAE (°C) | Bracket hit | Bracket log-loss | First-signal trades | P&L | 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence (yesterday's max) | 2.095 | 1.602 | 21.9% | 2.165 | — | — | — |
| Climatology (15-day smoothed) | 2.658 | 2.147 | 11.7% | 2.410 | — | — | — |
| XGBoost, original settings | 1.673 | 1.312 | 26.4% | 1.951 | 861 | +7.81 | −12.43 to +28.86 |
| XGBoost, validation-tuned | 1.677 | 1.309 | 26.1% | 1.955 | 867 | +8.11 | −12.68 to +29.30 |
| XGBoost + HKO forecast | **1.285** | **0.958** | **33.9%** | **1.701** | 654 | +3.93 | −14.09 to +22.70 |

On the 1,035 test days with an HKO forecast, XGBoost + HKO scores RMSE 1.168, against 1.175 for HKO's forecast alone. It also cuts HKO's bias from −0.13 °C to −0.01 °C.

Hourly, 1,388 test hours over 58 days. Bracket hit means floor(predicted max) = floor(actual max), the same definition as the daily table:

| Run | Final-max RMSE (°C) | Bracket log-loss | Bracket hit | First-signal trades | P&L | 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Running max so far | 2.516 | — | 44.2% | — | — | — |
| Per-hour average outcome | 0.959 | 1.025 | 56.9% | — | — | — |
| XGBoost hourly | **0.865** | **0.943** | **64.5%** | 403 | +6.80 | −3.36 to +18.30 |

### Takeaways

- Tuning on 2023 lowered validation RMSE (1.560 → 1.539) but not test RMSE (1.673 → 1.677). The original settings were already near the best, which matches Chris's RF result.
- HKO's own forecast is the biggest single gain (−0.39 °C RMSE). XGBoost mostly corrects HKO's small cold bias rather than adding skill on top.
- Every 95% P&L range crosses zero, so no model shows a reliable edge. The most accurate model trades least, because the market already prices in HKO's forecast.
