"""Unit tests for Ryan's XGBoost track: python -m unittest test_xgb_backtest.py -v"""
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

import xgb_common as C


def toy_markets():
    labels = ["25°C or below", "26°C", "27°C", "28°C or higher"]
    lo, hi = [np.nan, 26, 27, 28], [26, 27, 28, np.nan]
    return pd.DataFrame(dict(obs_date=pd.Timestamp("2026-10-01"), bracket=labels, bracket_low=lo, bracket_high=hi,
                             resolved_yes=[0, 1, 0, 0], event_slug="highest-temperature-in-hong-kong-on-october-1")).pipe(
        lambda m: m.assign(lo=pd.to_numeric(m.bracket_low).fillna(-np.inf), hi=pd.to_numeric(m.bracket_high).fillna(np.inf)))


class BracketProbabilities(unittest.TestCase):
    def test_daily_probabilities_sum_to_one_and_peak_at_forecast(self):
        pred = pd.DataFrame(dict(date=[pd.Timestamp("2026-10-01")], f=[26.5]))
        p = C.daily_bracket_probabilities(pred, toy_markets(), "f", 1.0)
        self.assertAlmostEqual(p.model_p.sum(), 1.0, places=9)
        self.assertEqual(p.loc[p.model_p.idxmax(), "bracket"], "26°C")
        self.assertTrue((p.time_hkt == pd.Timestamp("2026-10-01 00:00")).all())   # decision at midnight, no later

    def test_open_ended_brackets_take_the_tails(self):
        p = C.gauss_bracket_probs(26.5, 1.0, np.array([-np.inf, 28.0]), np.array([26.0, np.inf]))
        self.assertAlmostEqual(p[0], 0.3085, places=3); self.assertAlmostEqual(p[1], 0.0668, places=3)


class PriceTiming(unittest.TestCase):
    def test_uses_latest_price_at_or_before_cutoff(self):
        mk = toy_markets()
        pred = pd.DataFrame(dict(date=pd.Timestamp("2026-10-01"), hour=0, time_hkt=pd.Timestamp("2026-10-01"),
                                 bracket="26°C", model_p=[0.80]))
        prices = pd.DataFrame(dict(date=pd.Timestamp("2026-10-01"), bracket="26°C", yes_price=[0.30, 0.50, 0.95],
                                   time_hkt=pd.to_datetime(["2026-09-30 23:50", "2026-10-01 00:10", "2026-10-01 00:20"])))
        t, f, s = C.backtest(pred, prices, mk, 10, "toy")
        self.assertEqual(len(f), 1)
        self.assertAlmostEqual(f.price.iloc[0], 0.50)                     # 00:10 quote, never the later 00:20 one
        self.assertAlmostEqual(f.pnl.iloc[0], 1 - 0.50 - 0.05 * 0.5 * 0.5)

    def test_first_signal_counts_each_bracket_side_once(self):
        mk = toy_markets()
        pred = pd.DataFrame(dict(date=pd.Timestamp("2026-10-01"), hour=[0, 1, 2], bracket="26°C", model_p=0.9,
                                 time_hkt=pd.to_datetime(["2026-10-01 00:00", "2026-10-01 01:00", "2026-10-01 02:00"])))
        prices = pd.DataFrame(dict(date=pd.Timestamp("2026-10-01"), bracket="26°C", yes_price=[0.4],
                                   time_hkt=pd.to_datetime(["2026-09-30 22:00"])))
        t, f, s = C.backtest(pred, prices, mk, 10, "toy")
        self.assertEqual(len(t), 3); self.assertEqual(len(f), 1); self.assertEqual(f.hour.iloc[0], 0)

    def test_ten_minute_file_takes_precedence(self):
        with mock.patch.object(os.path, "isfile", return_value=True), \
             mock.patch.object(pd, "read_csv", return_value=pd.DataFrame(columns=["obs_date", "bracket", "yes_price", "time_hkt"])) as rc:
            _, lag, kind = C.load_prices()
        self.assertEqual(lag, 10); self.assertEqual(kind, "10-minute"); self.assertIn("pm_price_10min.csv", rc.call_args[0][0])


class HkoForecast(unittest.TestCase):
    XML = ("<description><![CDATA[Bulletin updated at 22:45 HKT 30/09/2026<br/><br/>"
           "Weather forecast for tomorrow (Thursday, 1 Oct 2026):<br/>Mainly cloudy. Temperatures ranging between "
           "25 and 30 degrees.<br/><br/>Outlook: Hot.]]></description>")

    def test_parse_bulletin(self):
        r = C.parse_bulletin(self.XML)
        self.assertEqual(r["issued"], pd.Timestamp("2026-09-30 22:45"))
        self.assertEqual(r["target"], pd.Timestamp("2026-10-01")); self.assertEqual(r["fmax"], 30)

    def test_committed_forecasts_are_issued_before_the_day(self):
        if not os.path.isfile(C.HKO_FORECAST_DAILY):
            self.skipTest("hko_forecast_daily.csv not built")
        f = pd.read_csv(C.HKO_FORECAST_DAILY, parse_dates=["date", "issued"])
        self.assertTrue((f.issued < f.date).all())


if __name__ == "__main__":
    unittest.main()
