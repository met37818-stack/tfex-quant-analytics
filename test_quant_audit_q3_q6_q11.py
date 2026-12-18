"""
Regression tests for Priority 1 & Priority 2 quant audit fixes (Q3, Q6, Q11)
in pre_market_radar.py.
"""

import datetime
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pandas as pd

import pre_market_radar as pmr


class TestQ3FeesSlippageAndIVRVHurdle(unittest.TestCase):
    def tearDown(self):
        report_file = "premarket_report_2026-12-17.html"
        if os.path.exists(report_file):
            os.remove(report_file)

    def test_net_rr_deducts_round_turn_fees_and_half_spread_slippage(self):
        # 3.0-pt gross target vs 3.0-pt gross stop: gross R:R is 1:1.0,
        # but after 0.50 pts round-turn friction -> 2.5 / 3.5 = 0.71 -> 1:0.7
        self.assertEqual(pmr._net_rr(target=953.0, entry=950.0, stop=947.0), "1:0.7")
        self.assertTrue(pmr._has_low_rr("short", 950.0, 953.0, 953.0, [947.0]))

        # Target smaller than round-turn friction yields 1:0.0 (flagged low R:R)
        self.assertEqual(pmr._net_rr(target=950.4, entry=950.0, stop=947.0), "1:0.0")
        self.assertTrue(pmr._has_low_rr("long", 949.0, 950.0, 947.0, [950.4]))

        # Invalid bracketing still returns n/a
        self.assertEqual(pmr._net_rr(target=949.0, entry=950.0, stop=947.0), "n/a")

    def test_dashboard_iv_rv_short_premium_hurdle_is_3_vol_pts(self):
        res_df = pd.DataFrame([
            {
                "strike": 950.0, "call_oi": 1000, "put_oi": 1000, "iv": 0.16,
                "gamma": 0.002, "call_gex_mb": 0.4, "put_gex_mb": -0.4,
                "net_gex_mb": 0.0, "cum_gex": 0.0,
            }
        ])
        iv_df = pd.DataFrame([
            {"strike": 950.0, "option_type": "C", "iv": 0.16},
            {"strike": 950.0, "option_type": "P", "iv": 0.16},
        ])

        def _render(iv_dec: float, rv_dec: float) -> str:
            vol_ts = [
                {"trade_date": "2026-12-16", "atm_iv": iv_dec, "rv_annualized": rv_dec},
            ]
            with patch.object(pmr, "execute_turso_sql", side_effect=AssertionError("No DB")):
                html_path = pmr.build_interactive_dashboard(
                    trade_date="2026-12-17",
                    futures_ref=950.0,
                    front_series="S50Z26",
                    next_series="S50H27",
                    res_df=res_df,
                    gamma_flip_cum=950.0,
                    call_wall=960.0,
                    put_wall=940.0,
                    max_pain=950.0,
                    iv_df_front=iv_df,
                    iv_df_next=iv_df,
                    foreign_regime="Neutral / Rebalancing",
                    vol_time_series=vol_ts,
                    write_public_index=False,
                )
            with open(html_path, "r", encoding="utf-8") as f:
                return f.read()

        # +1.5 vol pts (above old +0.5 hurdle, below new +3.0 hurdle) -> NOT favorable
        html_15 = _render(0.155, 0.140)
        self.assertNotIn("เอื้อต่อกลยุทธ์ขาย Premium", html_15)
        self.assertIn("ยังไม่คุ้ม Bid-Ask Spread", html_15)

        # +3.5 vol pts (>= +3.0 hurdle) -> favorable for selling premium
        html_35 = _render(0.175, 0.140)
        self.assertIn("เอื้อต่อกลยุทธ์ขาย Premium", html_35)


class TestQ6TrueMBPerPointGEX(unittest.TestCase):
    def test_gex_formula_is_true_mb_per_point_without_futures_ref_multiplier(self):
        trade_date = "2026-12-17"
        t_0_dt = datetime.date.fromisoformat(trade_date)
        expiry_front = pmr.get_series_expiry_date("S50Z26", t_0_dt)
        days_to_exp = max(0.5, (expiry_front - t_0_dt).days)
        t_years = days_to_exp / 365.0

        f_ref = 950.0
        k = 950.0
        r_rf = 0.02
        sigma = 0.16
        c_oi = 5000

        call_px = pmr.black76_price(f_ref, k, t_years, r_rf, sigma, "C")
        greeks = pmr.calculate_black76_greeks(f_ref, k, t_years, r_rf, sigma, "C")
        gamma_k = greeks["gamma"]
        expected_gex_mb_pt = gamma_k * c_oi * pmr.CONTRACT_MULTIPLIER / 1e6
        # True MB/pt is O(0.01), NOT O(10+) (which was multiplied by futures_ref=950)
        self.assertLess(expected_gex_mb_pt, 0.05)

        captured_gex = []

        def spy_dashboard(*args, **kwargs):
            captured_gex.append(float(kwargs["res_df"]["net_gex_mb"].sum()))
            return "premarket_report_test.html"

        def mock_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "SELECT MAX(trade_date) FROM eod_futures_series" in s:
                return (["max_d"], [[trade_date]])
            if "SELECT sent_at_bkk FROM analytics_premarket_log" in s:
                return (["sent_at_bkk"], [])
            if "SELECT DISTINCT trade_date FROM eod_futures_series" in s:
                return (["trade_date"], [[trade_date], ["2026-12-16"]])
            if "SELECT series, settlement_price, volume, oi FROM eod_futures_series" in s:
                return (
                    ["series", "settlement_price", "volume", "oi"],
                    [["S50Z26", f_ref, 50000, 200000], ["S50H27", f_ref + 2.0, 10000, 50000]],
                )
            if "thor_rate" in s:
                return (
                    ["trade_date", "thor_rate", "thor_1m_avg", "thor_3m_avg", "thor_6m_avg"],
                    [[trade_date, 2.0, 2.0, 2.0, 2.0]],
                )
            if "SELECT symbol, series, option_type, strike, settlement_price, oi, volume FROM eod_options_series" in s:
                return (
                    ["symbol", "series", "option_type", "strike", "settlement_price", "oi", "volume"],
                    [
                        ["S50Z26C950", "S50Z26", "C", k, call_px, c_oi, 100],
                        ["S50Z26P950", "S50Z26", "P", k, call_px, 0, 0],
                    ],
                )
            if "SELECT category, foreign_net, inst_net, local_net FROM eod_investor_types" in s:
                return (["category", "foreign_net", "inst_net", "local_net"], [["Equity Index Futures", 1000, -500, -500]])
            if "SELECT oi, volume FROM eod_market_stats" in s:
                return (["oi", "volume"], [[250000, 12000]])
            if "SELECT settlement_price FROM eod_futures_series" in s:
                return (["settlement_price"], [[f_ref - 1.0]])
            if "INSERT INTO analytics_premarket_log" in s:
                return ([], [])
            return ([], [])

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok"}
        buf = io.StringIO()
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "execute_turso_sql", side_effect=mock_sql),
            patch.object(pmr, "analyze_foreign_footprint", return_value={"cum_foreign_net": 0, "cost_basis": f_ref, "pnl_pts": 0.0, "pnl_status": "", "z_score": 0.0, "z_desc": "", "is_outlier": False, "divergence_text": "", "history_days": 0}),
            patch.object(pmr, "analyze_options_footprint", return_value={"foreign_call_net": 0, "foreign_put_net": 0, "call_intent": "", "put_intent": "", "top_calls": [], "top_puts": []}),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={"skew_25d": None, "skew_desc": "", "dealer_vanna": 0.0, "vanna_bias_desc": "", "dealer_charm": 0.0, "daily_breakeven_move": 0.0, "records_count": 0}),
            patch.object(pmr, "compute_intraday_rv", return_value={"rv_annualized": None, "bar_count": 0, "is_valid_rv": False, "iv_rv_spread": None, "vol_regime_desc": ""}),
            patch.object(pmr, "compute_volume_profile", return_value={"poc": None, "vah": None, "val": None, "warmup_days": 0, "valid_days": 0, "confluence_text": ""}),
            patch.object(pmr, "analyze_late_session_flow", return_value={"has_data": False}),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "build_interactive_dashboard", side_effect=spy_dashboard),
            patch("builtins.open", unittest.mock.mock_open()),
        ):
            with redirect_stdout(buf):
                pmr.run_premarket_radar(force=True, no_telegram=True, test_mode=False)

        self.assertEqual(len(captured_gex), 1)
        self.assertAlmostEqual(captured_gex[0], expected_gex_mb_pt, places=4)
        self.assertIn("MB/pt", buf.getvalue())
        self.assertLess(captured_gex[0], 0.05)


class TestQ11RollAdjustHalfDayAndWallsBeforeIVFilter(unittest.TestCase):
    def test_q11_1_foreign_footprint_roll_adjusts_spliced_series(self):
        # S50H27 starts on 2026-12-28 at 910.0 while S50Z26 settled at 920.0 on 2026-12-28 (-10 pt roll)
        inv_rows = [
            ["2026-12-30", 100],
            ["2026-12-29", 100],
            ["2026-12-28", 100],
            ["2026-12-25", 100],
            ["2026-12-24", 100],
        ]
        px_rows = [
            ["2026-12-30", 910.0],
            ["2026-12-29", 910.0],
            ["2026-12-28", 910.0],
        ]
        fb_rows = [
            ["2026-12-28", 920.0, 80000],  # overlap date: old front S50Z26 settled at 920.0
            ["2026-12-25", 920.0, 85000],
            ["2026-12-24", 920.0, 90000],
        ]

        def fp_sql(url, tok, sql, args=None):
            if "eod_investor_types" in sql:
                return (["trade_date", "foreign_net"], inv_rows)
            if "WHERE series = ?" in sql:
                return (["trade_date", "settlement_price"], px_rows)
            return (["trade_date", "settlement_price", "oi"], fb_rows)

        with patch.object(pmr, "execute_turso_sql", side_effect=fp_sql):
            res = pmr.analyze_foreign_footprint("http://x", "t", "2026-12-30", "S50H27", 910.0, lookback_days=60)

        self.assertEqual(res["history_days"], 5)
        self.assertAlmostEqual(res["cost_basis"], 910.0, places=2)
        self.assertAlmostEqual(res["pnl_pts"], 0.0, places=2)

    def test_q11_1_volume_profile_excludes_illiquid_pre_roll_days_when_valid_days_exist(self):
        # 2026-12-29 & 2026-12-28 are full valid days (330 bars) at 910.0;
        # 2026-12-25 is an illiquid pre-roll day (20 bars) at 950.0 with 99999 volume -> must be excluded
        prof_29 = json.dumps({"910.0": 1000.0})
        prof_28 = json.dumps({"910.0": 1000.0})
        prof_25 = json.dumps({"950.0": 99999.0})
        fp_valid = pmr._format_vp_fingerprint(1000.0, 910.0)
        fp_25 = pmr._format_vp_fingerprint(99999.0, 950.0)

        def vp_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "FROM daily_futures_volume_profile" in s:
                return (
                    ["trade_date", "bar_count", "max_captured_at_bkk", "profile_json", "fingerprint"],
                    [
                        ["2026-12-29", 330, "2026-12-29 16:54:00", prof_29, fp_valid],
                        ["2026-12-28", 330, "2026-12-28 16:54:00", prof_28, fp_valid],
                        ["2026-12-25", 20, "2026-12-25 16:54:00", prof_25, fp_25],
                    ],
                )
            if "GROUP BY dt" in s:
                return (
                    ["dt", "cnt", "raw_count", "max_ts", "sum_vol", "sum_last"],
                    [
                        ["2026-12-29", 330, 330, "2026-12-29 16:54:00", 1000.0, 910.0],
                        ["2026-12-28", 330, 330, "2026-12-28 16:54:00", 1000.0, 910.0],
                        ["2026-12-25", 20, 20, "2026-12-25 16:54:00", 99999.0, 950.0],
                    ],
                )
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=vp_sql):
            res = pmr.compute_volume_profile("http://x", "t", "2026-12-30", "S50H27", {}, 920.0, 900.0, 910.0)

        self.assertEqual(res["valid_days"], 2)
        self.assertEqual(res["poc"], 910.0)

    def test_q11_2_resample_cdc_stops_at_last_observed_and_rv_skips_half_day_upsert(self):
        trade_date = "2026-12-31"
        morning_start = datetime.datetime(2026, 12, 31, 9, 45, 0)
        # Half-day: 09:45 to 12:29 (165 bars), no afternoon session
        half_day_ticks = [
            ((morning_start + datetime.timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S"), 950.0 + (i % 5) * 0.2)
            for i in range(165)
        ]

        prices_1m = pmr.resample_cdc_to_1min_prices(half_day_ticks, trade_date)
        self.assertEqual(len(prices_1m), 165)

        upserts = []

        def rv_sql(url, tok, sql, args=None):
            if "INSERT INTO daily_realized_vol" in sql:
                upserts.append(args)
                return ([], [])
            if "ORDER BY captured_at_bkk DESC LIMIT 1" in sql:
                return (["last"], [[949.5]])
            return (["captured_at_bkk", "last"], half_day_ticks)

        with patch.object(pmr, "execute_turso_sql", side_effect=rv_sql):
            res = pmr.compute_intraday_rv("http://x", "t", trade_date, "S50H27", 0.15)

        self.assertEqual(res["bar_count"], 165)
        self.assertFalse(res["is_valid_rv"])
        self.assertEqual(len(upserts), 0)

    def test_q11_3_walls_and_max_pain_computed_before_nan_iv_filter(self):
        front_opts = pd.DataFrame([
            # Deep-ITM / 0-settlement strikes with NaN IV but huge OI
            {"strike": 850.0, "option_type": "C", "oi": 20000, "iv": float("nan")},
            {"strike": 850.0, "option_type": "P", "oi": 100, "iv": 0.25},
            {"strike": 950.0, "option_type": "C", "oi": 1000, "iv": 0.16},
            {"strike": 950.0, "option_type": "P", "oi": 1000, "iv": 0.16},
            {"strike": 1050.0, "option_type": "C", "oi": 100, "iv": 0.25},
            {"strike": 1050.0, "option_type": "P", "oi": 25000, "iv": float("nan")},
        ])

        call_wall, put_wall, max_pain, oi_df = pmr.compute_structural_walls_and_max_pain(front_opts)
        self.assertEqual(call_wall, 850.0)
        self.assertEqual(put_wall, 1050.0)
        # Payout at 850: 25000*(1050-850) = 5,000,000; at 950: 20000*100 + 25000*100 = 4,500,000; at 1050: 20000*200 = 4,000,000
        self.assertEqual(max_pain, 1050.0)
        self.assertEqual(int(oi_df.loc[oi_df["strike"] == 850.0, "call_oi"].values[0]), 20000)


if __name__ == "__main__":
    unittest.main()
