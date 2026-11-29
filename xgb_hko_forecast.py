"""Build the daily HKO official-forecast series used by xgb_hko_upgrade.py.

Reads the archived HKO Local Weather Forecast bulletins (hourly snapshots of LocalWeatherForecast.xml from the
data.gov.hk historical archive, downloaded with data_pipeline/fetch_flw.py) and keeps, for every date, the
latest stated maximum issued before midnight starting that date (so it is known at the end of day t-1).

Usage: python xgb_hko_forecast.py [bulletin_folder]      (default: data/flw_raw)
Output: out/hko_upgrade/hko_forecast_daily.csv  (date, hko_fcst, issued)  -- committed, so the archive is optional
"""
import glob
import os
import sys

import pandas as pd

import xgb_common as C


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else C.FLW_ARCHIVE
    files = sorted(glob.glob(os.path.join(folder, "*.xml")))
    if not files:
        raise FileNotFoundError(f"No bulletins in {folder}. Run: python data_pipeline/fetch_flw.py 20200101 20261123 data/flw_raw")
    rows = [C.parse_bulletin(open(f, encoding="utf-8", errors="replace").read()) for f in files]
    b = pd.DataFrame([r for r in rows if r]).drop_duplicates("issued").dropna(subset=["fmax", "target"])
    b = b[b.issued < b.target]                                   # issued before the forecast day starts
    daily = b.sort_values("issued").groupby("target").agg(hko_fcst=("fmax", "last"), issued=("issued", "last"))
    daily = daily.rename_axis("date").reset_index()
    os.makedirs(C.HKO_OUT, exist_ok=True)
    daily.to_csv(C.HKO_FORECAST_DAILY, index=False)
    print(f"{len(files):,} bulletins -> {len(daily):,} days with a forecast ({daily.date.min():%Y-%m-%d} .. {daily.date.max():%Y-%m-%d})")
    print("saved", C.HKO_FORECAST_DAILY)


if __name__ == "__main__":
    main()
