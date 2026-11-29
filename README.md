# ISOM 3360: XGBoost track (Ryan)

This repo holds Ryan's part of the ISOM 3360 group project: predicting the Hong Kong Observatory's daily maximum temperature, then comparing and trading the forecasts against Polymarket's "Highest temperature in Hong Kong" 1 °C brackets. The team repo holds the other members' models; this track uses the same split, data and scoring as Chris's RF track, so the numbers can be compared side by side.

Everything runs from the files checked in here. No downloads are needed to reproduce the results.

## 60-second fast track

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python xgb_daily.py          # day-ahead XGBoost: original vs tuned, plus persistence and climatology baselines
python xgb_hko_upgrade.py    # upgrade: HKO's official forecast as an input
python xgb_hourly.py         # within-day model: bracket probabilities every hour
python xgb_backtest.py       # trading backtest of all four models against Polymarket
python -m unittest test_xgb_backtest.py -v
```

The four scripts take about a minute in total (tested with Python 3.12). Each one prints its scores and writes CSV evidence under `out/`.

## What's in here

| Path | What it is |
| --- | --- |
| `xgb_common.py` | Shared paths, metrics (SSE, RMSE, MAE, bias, bracket hit, bracket log-loss), bracket probabilities, the backtest engine and the HKO bulletin parser |
| `xgb_daily.py` | Day-ahead XGBoost with the progress-report settings vs settings tuned on 2023 (24-setting grid, early stopping) → `out/daily/` |
| `xgb_hko_forecast.py` | Turns archived HKO Local Weather Forecast bulletins into one stated maximum per day, issued before midnight → `out/hko_upgrade/hko_forecast_daily.csv` (committed) |
| `xgb_hko_upgrade.py` | XGBoost plus HKO's forecast; compares training on 2010+ (forecast missing before 2020) vs 2020+ → `out/hko_upgrade/` |
| `xgb_hourly.py` | Within-day XGBoost classifier: given the running max at hour h, the chance of each bracket → `out/hourly/` |
| `xgb_features.py` | Feature definitions for the hourly model and the daily prior |
| `xgb_backtest.py` | Backtest of all four models → `out/backtest/` |
| `test_xgb_backtest.py` | Unit tests: bracket probabilities, price timing, first-signal counting, bulletin parsing, no look-ahead |
| `data/` | Inputs: `hko_training_set.csv` (34 lagged HKO features, 2010 → 2026-11-25), `pm_markets_cleaned.csv`, `pm_price_10min.csv`, `hourly/hourly_frame.csv` + `hourly/daily_table.csv` (HKO hourly observations, Jul 2020 → 4 Nov 2026) |
| `data_pipeline/` | The scrapers that collected the data (network required): `hko_hourly_scraper.py` (hourly HKO station CSVs from the data.gov.hk archive), `fetch_flw.py` (HKO forecast bulletins), `fetch_pm_10min.py` (Polymarket 10-minute prices) |

To rebuild the HKO forecast series from raw bulletins (about 60k files, not committed), run `python data_pipeline/fetch_flw.py 20200101 20261123 data/flw_raw` and then `python xgb_hko_forecast.py`. To refresh prices, run `python data_pipeline/fetch_pm_10min.py data/pm_markets_cleaned.csv data/pm_price_10min.csv`.

## Method

- **Split:** train 2010–2022, tune on 2023, test 2024-01-01 → 2026-11-25 (1,060 days). Each model is refit on 2010–2023 and predicts the test period once.
- **Day-ahead inputs:** 34 lagged weather features, all known by the end of day t−1. XGBoost handles the few missing values itself, so nothing is imputed.
- **Tuning:** 24 settings (depth {2,3,4,6} × learning rate {0.03,0.1} × min child weight {1,5,20}), each trained on 2010–2022 and early-stopped on 2023. The setting with the lowest 2023 RMSE wins.
- **Bracket probabilities:** Normal(prediction, σ), where σ is the 2023 validation residual SD, renormalised over each day's listed brackets.
- **HKO upgrade:** the latest maximum HKO stated before midnight (60,118 bulletins → 2,470 days), plus that forecast minus yesterday's max. The archive starts in 2020, so training on 2020+ is compared with 2010+ on 2023. The 2020+ version wins.
- **Hourly model:** predicts d = floor(final max) − floor(running max), 9 classes. Predicted max = floor(running max) + E[d] + 0.5. A daily XGBoost prior trained on 2010–2019 is one of the inputs. Train 1 Jul 2020 → 30 Jun 2026, validate Jul–Aug 2026, test 1 Sep → 4 Nov 2026.
- **Backtest:**
  - Buy Yes or No when model probability − price − fee > 5c, with fee 0.05·p·(1−p) and $1 per contract.
  - Day-ahead models use the last 10-minute price at or before 00:10 on the day. The hourly model uses the price at or before h:10, after the h:00 reading is out.
  - Each date × bracket × side counts once (first signal). The 95% range is a bootstrap over days.
  - No model uses market prices as an input.

## Results

Day-ahead, 1,060 test days. P&L is per $1 contract over the 233 market days (16 Mar → 14 Nov 2026).

| Run | RMSE (°C) | MAE (°C) | Bracket hit | Bracket log-loss | First-signal trades | P&L | 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Persistence (yesterday's max) | 2.095 | 1.602 | 21.9% | 2.165 | — | — | — |
| Climatology (15-day smoothed) | 2.658 | 2.147 | 11.7% | 2.410 | — | — | — |
| XGBoost, original settings | 1.673 | 1.312 | 26.4% | 1.951 | 861 | +7.81 | −12.43 to +28.86 |
| XGBoost, validation-tuned | 1.677 | 1.309 | 26.1% | 1.955 | 867 | +8.11 | −12.68 to +29.30 |
| XGBoost + HKO forecast | **1.285** | **0.958** | **33.9%** | **1.701** | 654 | +3.93 | −14.09 to +22.70 |

On the 1,035 test days with an HKO forecast, XGBoost + HKO scores RMSE 1.168, against 1.175 for HKO's forecast alone. It also cuts HKO's bias from −0.13 °C to −0.01 °C.

Hourly, 1,388 test hours over 58 days:

| Run | Final-max RMSE (°C) | Bracket log-loss | Bracket hit | First-signal trades | P&L | 95% range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Running max so far | 2.516 | — | — | — | — | — |
| Per-hour average outcome | 0.959 | 1.025 | 58.8% | — | — | — |
| XGBoost hourly | **0.865** | **0.943** | **62.0%** | 403 | +6.80 | −3.36 to +18.30 |

### Takeaways

- Tuning on 2023 lowered validation RMSE (1.560 → 1.539) but not test RMSE (1.673 → 1.677). The original settings were already near the best, which matches Chris's RF result.
- HKO's own forecast is the biggest single gain (−0.39 °C RMSE). XGBoost mostly corrects HKO's small cold bias rather than adding skill on top.
- Every 95% P&L range crosses zero, so no model shows a reliable edge. The most accurate model trades least, because the market already prices in HKO's forecast.
