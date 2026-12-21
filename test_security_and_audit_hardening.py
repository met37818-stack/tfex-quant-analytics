"""Regression tests for security and audit hardening in tfex-quant-analytics."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pandas as pd

import pre_market_radar as pmr
from test_critical_fixes import _make_sql_mock
from test_playbook_honesty import _playbook


class TestSecurityAndAuditHardening(unittest.TestCase):
    def test_redact_err_scrubs_secrets_and_urls(self):
        secret = "super-secret-turso-token-123"
        raw = (
            f"failed https://api.telegram.org/bot123456:ABCdef_XYZ/sendMessage "
            f"libsql://my-db.turso.io Bearer abc.def.ghi "
            f"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig123 {secret}"
        )
        cleaned = pmr._redact_err(raw, secret)
        self.assertNotIn("123456:ABCdef_XYZ", cleaned)
        self.assertNotIn("my-db.turso.io", cleaned)
        self.assertNotIn("abc.def.ghi", cleaned)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", cleaned)
        self.assertNotIn(secret, cleaned)

    def test_black76_rejects_invalid_option_type(self):
        self.assertEqual(pmr.black76_price(920.0, 920.0, 0.1, 0.015, 0.15, "X"), 0.0)
        self.assertIsNone(pmr.calculate_implied_vol(10.0, 920.0, 920.0, 0.1, 0.015, "X"))
        greeks = pmr.calculate_black76_greeks(920.0, 920.0, 0.1, 0.015, 0.15, "X")
        self.assertEqual(greeks["delta"], 0.0)
        self.assertEqual(greeks["gamma"], 0.0)

    def test_options_footprint_new_strike_has_zero_prev_oi_and_none_div(self):
        def fake_sql(url, tok, sql, args=None):
            if "eod_investor_types" in sql:
                return (["category", "foreign_net"], [["Call Options", 100], ["Put Options", -50]])
            if "eod_options_series" in sql:
                # T_-1 has no 950C strike
                return (["option_type", "strike", "settlement_price", "oi"], [["C", 920.0, 14.0, 500]])
            return ([], [])

        t0_df = pd.DataFrame([
            {"option_type": "C", "strike": 950.0, "settlement_price": 5.0, "oi": 250},
        ])
        with patch.object(pmr, "execute_turso_sql", side_effect=fake_sql):
            res = pmr.analyze_options_footprint(
                "https://x", "t", "2026-11-20", "2026-11-19", "S50Z26",
                920.0, 918.0, 0.1, 0.103, 0.015, front_opts_t0_df=t0_df,
            )
        self.assertEqual(res["top_call_strike"], 950.0)
        self.assertEqual(res["top_call_doi"], 250)
        self.assertIsNone(res["top_call_div"])

    def test_volume_profile_monotonic_prev_vol_prevents_double_count(self):
        rows = [
            ("2026-11-20 09:45:00", 920.0, 100.0),
            ("2026-11-20 09:46:00", 920.0, 80.0),   # transient dip
            ("2026-11-20 09:47:00", 920.0, 120.0),  # rebound adds only 20, not 40
        ]
        prof = pmr._aggregate_volume_profile_day(rows)
        self.assertAlmostEqual(prof[920.0], 120.0)

    def test_volume_profile_uses_minute_count_column_separately_from_bar_count(self):
        day18_json = json.dumps({"918.0": 500.0})
        day20_bars = [(f"2026-11-20 09:{45 + i:02d}:00", 920.0, 100.0 + i * 10.0) for i in range(10)]
        upserts = []

        def fake_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "FROM daily_futures_volume_profile" in s:
                # raw bar_count=400, but minute_count=200 (<310) -> must NOT count as valid_day
                return (
                    ["trade_date", "bar_count", "max_captured_at_bkk", "profile_json", "fingerprint", "minute_count"],
                    [["2026-11-18", 400, "2026-11-18 16:54:00", day18_json, "fp", 200]],
                )
            if "GROUP BY dt" in s:
                return (["dt", "cnt", "raw_count", "max_ts", "sum_vol", "sum_last"], [])
            if "INSERT INTO daily_futures_volume_profile" in s:
                upserts.append(args)
                return ([], [])
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=fake_sql):
            res = pmr.compute_volume_profile(
                "https://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0, t0_bars=day20_bars
            )
        self.assertEqual(res["valid_days"], 0)
        self.assertEqual(len(upserts), 1)
        # 8 columns: trade_date, symbol, bar_count, minute_count, max_ts, fp, profile_json, updated_at
        self.assertEqual(len(upserts[0]), 8)
        self.assertEqual(upserts[0][2], 10)  # bar_count
        self.assertEqual(upserts[0][3], 10)  # minute_count

    def test_playbook_stop_target_invariants_and_html_escape(self):
        msg = _playbook(
            front_series='S50Z26<script>x</script>',
            flow_regime='New Long Build-up',
            tactical_levels={
                "sup_2": 995.0, "sup_1": 980.0, "res_1": 970.0, "res_2": 1010.0,
                "sup_2_oi": 100, "sup_1_oi": 100, "res_1_oi": 100, "res_2_oi": 100,
            },
            lower_1sd=975.0,
            upper_1sd=985.0,
            max_pain=972.0,
            foreign_footprint={"cost_basis": 900.0, "cum_foreign_net": 1000, "pnl_status": "", "z_desc": ""},
            late_session={"has_data": True, "late_fut_delta": None, "late_basis_close": None, "late_basis_delta": None},
        )
        self.assertNotIn("<script>", msg)
        self.assertIn("&lt;script&gt;", msg)
        # long_entry_lo=975.0, sup_2=995.0 >= 975, cost_basis=900 is >25 pts away -> clamped to 972
        self.assertIn("ตัดขาดทุนต่ำกว่า <b>972</b>", msg)
        # long targets filtered above long_entry_hi=980 -> fallback 985
        self.assertIn("เป้าหมาย <b>985</b>", msg)
        # late_session None delta -> moved to pending, never crashes formatting
        self.assertIn("ข้อมูลท้ายตลาด 16:30–16:55", msg)

    def test_dashboard_validates_trade_date_and_matches_iv_rv_dates(self):
        res_df = pd.DataFrame([{
            "strike": 920.0, "call_oi": 100, "put_oi": 100, "iv": 0.12, "gamma": 0.002,
            "call_gex_mb": 1.0, "put_gex_mb": -1.0, "net_gex_mb": 0.0, "cum_gex": 0.0,
        }])
        with self.assertRaises(ValueError):
            pmr.build_interactive_dashboard(
                trade_date="../../evil", futures_ref=920.0, front_series="S50Z26", next_series="S50Z26",
                res_df=res_df, gamma_flip_cum=float("nan"), call_wall=940.0, put_wall=900.0, max_pain=920.0,
                iv_df_front=pd.DataFrame(), iv_df_next=pd.DataFrame(), foreign_regime="Neutral",
                write_public_index=False,
            )

        out_path = pmr.build_interactive_dashboard(
            trade_date="2099-01-02", futures_ref=920.0, front_series="S50Z26", next_series="S50Z26",
            res_df=res_df, gamma_flip_cum=float("nan"), call_wall=940.0, put_wall=900.0, max_pain=920.0,
            iv_df_front=pd.DataFrame(), iv_df_next=pd.DataFrame(), foreign_regime="Neutral",
            vol_time_series=[
                {"trade_date": "2099-01-01", "atm_iv": 0.15, "rv_annualized": 0.10},
                {"trade_date": "2099-01-02", "atm_iv": 0.25, "rv_annualized": None},
            ],
            write_public_index=False,
        )
        try:
            content = open(out_path, encoding="utf-8").read()
            # Matched common date is 2099-01-01 -> +5.00%, NOT mismatched 0.25 - 0.10 = +15.00%
            self.assertIn("IV–RV Spread (2099-01-01)", content)
            self.assertIn("+5.00%", content)
            self.assertNotIn("+15.00%", content)
            self.assertNotIn("pointer-events: none !important;", content)
        finally:
            if os.path.exists(out_path):
                os.remove(out_path)

    def test_missing_telegram_creds_without_flag_skips_db_log(self):
        base_sql = _make_sql_mock()
        seen_sql = []

        def tracking_sql(url, tok, sql, args=None, **kwargs):
            seen_sql.append(" ".join(sql.split()))
            return base_sql(url, tok, sql, args)

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok123456"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(pmr, "load_dotenv"),
            patch.object(pmr, "execute_turso_sql", side_effect=tracking_sql),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "compute_intraday_rv", return_value={
                "rv_annualized": 0.10, "bar_count": 320, "is_valid_rv": True, "iv_rv_spread": 2.0, "vol_regime_desc": "",
            }),
            patch.object(pmr, "compute_volume_profile", return_value={
                "poc": 920.0, "vah": 925.0, "val": 915.0, "warmup_days": 5, "valid_days": 5, "confluence_text": "",
            }),
            patch.object(pmr, "analyze_late_session_flow", return_value={"has_data": False, "late_session_desc": ""}),
            patch.object(pmr, "analyze_options_footprint", return_value={
                "foreign_call_net": 0, "foreign_put_net": 0, "top_call_strike": None, "top_put_strike": None,
                "call_intent": "", "put_intent": "",
            }),
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 100, "cost_basis": 915.0, "pnl_status": "", "z_score": 0.0, "z_desc": "",
                "divergence_text": "", "history_days": 10,
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6, "skew_25d": 1.0, "p_iv_pct": 15.0, "c_iv_pct": 14.0, "skew_desc": "",
                "daily_breakeven_move": 7.5, "theta_gamma_ratio": 25.0, "dealer_vanna": 10.0, "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", return_value=os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")),
            redirect_stdout(io.StringIO()),
        ):
            pmr.run_premarket_radar(force=True, no_telegram=False, test_mode=False)

        self.assertFalse(any("INSERT INTO analytics_premarket_log" in q for q in seen_sql))

    def test_nan_iv_strike_oi_retained_in_res_df(self):
        base_sql = _make_sql_mock(
            options_rows=[
                ["S50Z26C900", "S50Z26", "C", 900.0, 28.0, 1500, 100],
                ["S50Z26P900", "S50Z26", "P", 900.0, 8.0, 2000, 120],
                ["S50Z26C920", "S50Z26", "C", 920.0, 14.0, 2500, 200],
                ["S50Z26P920", "S50Z26", "P", 920.0, 14.0, 2200, 180],
                ["S50Z26C940", "S50Z26", "C", 940.0, 0.0, 9999, 0],  # unsolvable IV, huge OI
            ]
        )
        captured_df = {}

        def capture_dash(**kwargs):
            captured_df["res_df"] = kwargs["res_df"]
            return os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok123456"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(pmr, "load_dotenv"),
            patch.object(pmr, "execute_turso_sql", side_effect=base_sql),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "compute_intraday_rv", return_value={
                "rv_annualized": 0.10, "bar_count": 320, "is_valid_rv": True, "iv_rv_spread": 2.0, "vol_regime_desc": "",
            }),
            patch.object(pmr, "compute_volume_profile", return_value={
                "poc": 920.0, "vah": 925.0, "val": 915.0, "warmup_days": 5, "valid_days": 5, "confluence_text": "",
            }),
            patch.object(pmr, "analyze_late_session_flow", return_value={"has_data": False, "late_session_desc": ""}),
            patch.object(pmr, "analyze_options_footprint", return_value={
                "foreign_call_net": 0, "foreign_put_net": 0, "top_call_strike": None, "top_put_strike": None,
                "call_intent": "", "put_intent": "",
            }),
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 100, "cost_basis": 915.0, "pnl_status": "", "z_score": 0.0, "z_desc": "",
                "divergence_text": "", "history_days": 10,
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6, "skew_25d": 1.0, "p_iv_pct": 15.0, "c_iv_pct": 14.0, "skew_desc": "",
                "daily_breakeven_move": 7.5, "theta_gamma_ratio": 25.0, "dealer_vanna": 10.0, "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", side_effect=capture_dash),
            redirect_stdout(io.StringIO()),
        ):
            pmr.run_premarket_radar(force=True, no_telegram=True, test_mode=False)

        df = captured_df["res_df"]
        row_940 = df[df["strike"] == 940.0]
        self.assertEqual(len(row_940), 1)
        self.assertEqual(int(row_940["call_oi"].values[0]), 9999)
        self.assertEqual(float(row_940["net_gex_mb"].values[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
