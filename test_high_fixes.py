"""Unit tests for Phase 2 (High #3, #4, #5, #6) fixes in pre_market_radar.py."""

import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import pre_market_radar as pmr
from test_critical_fixes import _make_sql_mock


class TestHighFixes(unittest.TestCase):
    def test_high_3_telegram_failure_skips_db_log_and_exits_1(self):
        call_order = []
        base_sql = _make_sql_mock()

        def tracking_sql(url, tok, sql, args=None, **kwargs):
            if "INSERT INTO analytics_premarket_log" in " ".join(sql.split()):
                call_order.append("db_log")
            return base_sql(url, tok, sql, args)

        def fake_telegram(**kwargs):
            call_order.append("telegram")
            return False

        env = {
            "TURSO_DATABASE_URL": "https://example.turso.io",
            "TURSO_AUTH_TOKEN": "tok",
            "TELEGRAM_BOT_TOKEN": "tg-tok",
            "TELEGRAM_CHAT_ID": "12345",
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "execute_turso_sql", side_effect=tracking_sql),
            patch.object(pmr, "send_telegram_alert", side_effect=fake_telegram),
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 100, "cost_basis": 915.0, "pnl_status": "Profit",
                "z_score": 0.5, "z_desc": "Normal", "divergence_text": "Neutral", "history_days": 60,
            }),
            patch.object(pmr, "analyze_options_footprint", return_value={
                "foreign_call_net": 0, "foreign_put_net": 0,
                "top_call_strike": None, "top_call_doi": 0, "top_call_div": None, "call_intent": "None",
                "top_put_strike": None, "top_put_doi": 0, "top_put_div": None, "put_intent": "None",
            }),
            patch.object(pmr, "compute_intraday_rv", return_value={
                "bar_count": 0, "rv_annualized": None, "iv_rv_spread": None, "is_valid_rv": False, "vol_regime_desc": "",
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "compute_volume_profile", return_value={
                "poc": None, "vah": None, "val": None, "valid_days": 0, "warmup_days": 0, "confluence_text": "",
            }),
            patch.object(pmr, "analyze_late_session_flow", return_value={
                "has_data": False, "late_fut_delta": None, "late_basis_close": None, "late_basis_delta": None, "late_session_desc": "",
            }),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6, "skew_25d": 1.0, "p_iv_pct": 15.0, "c_iv_pct": 14.0, "skew_desc": "",
                "daily_breakeven_move": 7.5, "theta_gamma_ratio": 25.0, "dealer_vanna": 10.0, "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", return_value=os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")),
        ):
            with self.assertRaises(SystemExit) as ctx:
                pmr.run_premarket_radar(force=True, no_telegram=False, test_mode=False)
            self.assertEqual(ctx.exception.code, 1)

        self.assertEqual(call_order, ["telegram"])

    def test_high_3_telegram_runs_before_db_log_on_success(self):
        call_order = []
        base_sql = _make_sql_mock()

        def tracking_sql(url, tok, sql, args=None, **kwargs):
            if "INSERT INTO analytics_premarket_log" in " ".join(sql.split()):
                call_order.append("db_log")
            return base_sql(url, tok, sql, args)

        def fake_telegram(**kwargs):
            call_order.append("telegram")
            return True

        env = {
            "TURSO_DATABASE_URL": "https://example.turso.io",
            "TURSO_AUTH_TOKEN": "tok",
            "TELEGRAM_BOT_TOKEN": "tg-tok",
            "TELEGRAM_CHAT_ID": "12345",
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "execute_turso_sql", side_effect=tracking_sql),
            patch.object(pmr, "send_telegram_alert", side_effect=fake_telegram),
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 100, "cost_basis": 915.0, "pnl_status": "Profit",
                "z_score": 0.5, "z_desc": "Normal", "divergence_text": "Neutral", "history_days": 60,
            }),
            patch.object(pmr, "analyze_options_footprint", return_value={
                "foreign_call_net": 0, "foreign_put_net": 0,
                "top_call_strike": None, "top_call_doi": 0, "top_call_div": None, "call_intent": "None",
                "top_put_strike": None, "top_put_doi": 0, "top_put_div": None, "put_intent": "None",
            }),
            patch.object(pmr, "compute_intraday_rv", return_value={
                "bar_count": 0, "rv_annualized": None, "iv_rv_spread": None, "is_valid_rv": False, "vol_regime_desc": "",
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "compute_volume_profile", return_value={
                "poc": None, "vah": None, "val": None, "valid_days": 0, "warmup_days": 0, "confluence_text": "",
            }),
            patch.object(pmr, "analyze_late_session_flow", return_value={
                "has_data": False, "late_fut_delta": None, "late_basis_close": None, "late_basis_delta": None, "late_session_desc": "",
            }),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6, "skew_25d": 1.0, "p_iv_pct": 15.0, "c_iv_pct": 14.0, "skew_desc": "",
                "daily_breakeven_move": 7.5, "theta_gamma_ratio": 25.0, "dealer_vanna": 10.0, "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", return_value=os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")),
        ):
            pmr.run_premarket_radar(force=True, no_telegram=False, test_mode=False)

        self.assertEqual(call_order, ["telegram", "db_log"])

    def test_high_4_fetch_volatility_time_series_queries_desc_and_sorts_asc(self):
        seen_sql = []

        def fake_sql(url, tok, sql, args=None):
            seen_sql.append(" ".join(sql.split()))
            if "analytics_premarket_log" in sql:
                return (["trade_date", "atm_iv"], [["2026-11-19", 0.15], ["2026-11-18", 0.14]])
            return (["trade_date", "rv_annualized", "bar_count"], [["2026-11-19", 0.12, 340], ["2026-11-18", 0.11, 335]])

        with patch.object(pmr, "execute_turso_sql", side_effect=fake_sql):
            series = pmr.fetch_volatility_time_series("http://x", "t", "2026-11-20", 0.16, 0.13, True, lookback_days=60)

        self.assertTrue(all("ORDER BY trade_date DESC LIMIT ?" in q for q in seen_sql))
        self.assertEqual([d["trade_date"] for d in series], ["2026-11-18", "2026-11-19", "2026-11-20"])

    def test_high_5_compute_intraday_rv_gates_on_observed_buckets_not_ffill(self):
        # Only 2 observed ticks (09:45 and 16:55) -> ffill produces 355, but observed is 2 (< 10)
        two_ticks = [("2026-11-20 09:45:00", 920.0), ("2026-11-20 16:55:00", 921.0)]
        with patch.object(pmr, "execute_turso_sql", return_value=(None, two_ticks)):
            res2 = pmr.compute_intraday_rv("http://x", "t", "2026-11-20", "S50Z26", 0.15)
        self.assertEqual(res2["bar_count"], 2)
        self.assertFalse(res2["is_valid_rv"])
        self.assertIsNone(res2["rv_annualized"])

        # 15 observed ticks -> ffill would be 355 (>= 310), but observed is 15 -> is_valid_rv must be False
        fifteen_ticks = [(f"2026-11-20 09:{45 + i:02d}:00", 920.0 + i * 0.1) for i in range(15)]
        upserted = []

        def fake_sql(url, tok, sql, args=None):
            if "INSERT INTO daily_realized_vol" in sql:
                upserted.append(args)
                return ([], [])
            if "ORDER BY captured_at_bkk DESC LIMIT 1" in sql:
                return (["last"], [[919.5]])
            return (["captured_at_bkk", "last"], fifteen_ticks)

        with patch.object(pmr, "execute_turso_sql", side_effect=fake_sql):
            res15 = pmr.compute_intraday_rv("http://x", "t", "2026-11-20", "S50Z26", 0.15)
        self.assertEqual(res15["bar_count"], 15)
        self.assertFalse(res15["is_valid_rv"])
        self.assertEqual(len(upserted), 0)

    def test_high_6_greeks_edge_skips_null_gamma_row_without_discarding_valid_rows(self):
        rows = [
            ["S50Z26C900", "C", 900.0, 0.16, 0.62, None, -0.9, 12.0, -0.4, 0.02, 5000],
            ["S50Z26C910", "C", 910.0, 0.15, 0.25, 0.0024, -0.8, 11.0, -0.3, 0.01, 6000],
            ["S50Z26P930", "P", 930.0, 0.18, -0.25, 0.0022, -0.7, 10.0, -0.2, 0.01, 7000],
        ]
        with patch.object(pmr, "execute_turso_sql", return_value=(["x"] * 11, rows)):
            edge = pmr.analyze_options_greeks_edge("http://x", "t", "2026-11-20", "S50Z26", 920.0, 0.01, 30 / 365.0)
        self.assertEqual(edge["records_count"], 2)
        self.assertIsNotNone(edge["skew_25d"])

    def test_high_6_explicit_error_states_and_loud_failures(self):
        with patch.object(pmr, "execute_turso_sql", side_effect=RuntimeError("db down")):
            ff = pmr.analyze_foreign_footprint("http://x", "t", "2026-11-20", "S50Z26", 920.0)
            self.assertIsNone(ff["cost_basis"])
            self.assertIsNone(ff["cum_foreign_net"])
            self.assertIsNone(ff["z_score"])
            self.assertIn("error", ff)

            ofp = pmr.analyze_options_footprint("http://x", "t", "2026-11-20", "2026-11-19", "S50Z26", 920.0, 918.0, 0.1, 0.103, 0.01)
            self.assertIsNone(ofp["foreign_call_net"])
            self.assertIsNone(ofp["foreign_put_net"])
            self.assertIn("error", ofp)
            self.assertNotIn("ไม่มีการเปลี่ยนแปลง OI", ofp["call_intent"])

            vp = pmr.compute_volume_profile("http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0)
            self.assertEqual(vp["confluence_text"], "[VOLUME PROFILE UNAVAILABLE]")
            self.assertIn("error", vp)

        # compute_intraday_rv must fail loudly if daily_realized_vol UPSERT fails (when bar_count >= 310)
        import datetime as _dt
        morning_start = _dt.datetime(2026, 11, 20, 9, 45, 0)
        afternoon_start = _dt.datetime(2026, 11, 20, 13, 45, 0)
        ticks = [
            ((morning_start + _dt.timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S"), 920.0 + i * 0.01)
            for i in range(165)
        ] + [
            ((afternoon_start + _dt.timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S"), 921.65 + i * 0.01)
            for i in range(160)
        ]

        def fail_upsert_sql(url, tok, sql, args=None):
            if "INSERT INTO daily_realized_vol" in sql:
                raise RuntimeError("upsert failed")
            if "ORDER BY captured_at_bkk DESC LIMIT 1" in sql:
                return (["last"], [[919.5]])
            return (["captured_at_bkk", "last"], ticks)

        with patch.object(pmr, "execute_turso_sql", side_effect=fail_upsert_sql):
            with self.assertRaises(RuntimeError):
                pmr.compute_intraday_rv("http://x", "t", "2026-11-20", "S50Z26", 0.15)

        # build_interactive_dashboard must fail loudly if writing public/index.html fails
        res_df = pd.DataFrame([{
            "strike": 920.0, "call_oi": 100, "put_oi": 100, "iv": 0.15, "gamma": 0.002,
            "call_gex_mb": 1.0, "put_gex_mb": -1.0, "net_gex_mb": 0.0, "cum_gex": 0.0,
        }])
        iv_df = pd.DataFrame([
            {"strike": 920.0, "option_type": "C", "iv": 0.15},
            {"strike": 920.0, "option_type": "P", "iv": 0.15},
        ])
        real_replace = os.replace

        def fail_public_replace(src, dst, *args, **kwargs):
            if str(dst).endswith(os.path.join("public", "index.html")):
                raise PermissionError("read-only public dir")
            return real_replace(src, dst, *args, **kwargs)

        try:
            with patch("os.replace", side_effect=fail_public_replace):
                with self.assertRaises(PermissionError):
                    pmr.build_interactive_dashboard(
                        trade_date="2099-01-01", futures_ref=920.0, front_series="S50Z26", next_series="S50H27",
                        res_df=res_df, gamma_flip_cum=920.0, call_wall=940.0, put_wall=900.0, max_pain=920.0,
                        iv_df_front=iv_df, iv_df_next=iv_df, foreign_regime="Neutral",
                    )
        finally:
            if os.path.exists("premarket_report_2099-01-01.html"):
                os.remove("premarket_report_2099-01-01.html")


if __name__ == "__main__":
    unittest.main()
