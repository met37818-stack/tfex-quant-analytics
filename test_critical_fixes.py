"""Unit tests for Critical #1 and Critical #2 fixes in pre_market_radar.py."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pre_market_radar as pmr


def _make_sql_mock(
    futures_rows=None,
    options_rows=None,
):
    if futures_rows is None:
        futures_rows = [["S50Z26", 920.0, 10000, 200000], ["S50H27", 922.0, 2000, 50000]]
    if options_rows is None:
        # Valid ITM/ATM option prices so Black-76 IV solves cleanly
        options_rows = [
            ["S50Z26C900", "S50Z26", "C", 900.0, 28.0, 1500, 100],
            ["S50Z26P900", "S50Z26", "P", 900.0, 8.0, 2000, 120],
            ["S50Z26C920", "S50Z26", "C", 920.0, 14.0, 2500, 200],
            ["S50Z26P920", "S50Z26", "P", 920.0, 14.0, 2200, 180],
            ["S50Z26C940", "S50Z26", "C", 940.0, 6.0, 3000, 150],
            ["S50Z26P940", "S50Z26", "P", 940.0, 26.0, 1000, 80],
        ]

    def fake_sql(url, tok, sql, args=None, **kwargs):
        s = " ".join(sql.split())
        if "SELECT MAX(trade_date) FROM eod_futures_series" in s:
            return (["max_d"], [["2026-11-20"]])
        if "SELECT sent_at_bkk FROM analytics_premarket_log" in s:
            return (["sent_at_bkk"], [])
        if "SELECT DISTINCT trade_date FROM eod_futures_series" in s:
            return (["trade_date"], [["2026-11-20"], ["2026-11-19"]])
        if "SELECT series, settlement_price, volume, oi FROM eod_futures_series" in s:
            return (["series", "settlement_price", "volume", "oi"], futures_rows)
        if "thor_rate" in s:
            return (
                ["trade_date", "thor_rate", "thor_1m_avg", "thor_3m_avg", "thor_6m_avg"],
                [["2026-11-20", 1.5, 1.5, 1.5, 1.5]],
            )
        if "SELECT symbol, series, option_type, strike, settlement_price, oi, volume FROM eod_options_series" in s:
            return (
                ["symbol", "series", "option_type", "strike", "settlement_price", "oi", "volume"],
                options_rows,
            )
        if "SELECT category, foreign_net, inst_net, local_net FROM eod_investor_types" in s:
            return (["category", "foreign_net", "inst_net", "local_net"], [["Equity Index Futures", 500, -200, -300]])
        if "SELECT oi, volume FROM eod_market_stats" in s:
            return (["oi", "volume"], [[250000, 12000]])
        if "SELECT settlement_price FROM eod_futures_series" in s:
            return (["settlement_price"], [[918.0]])
        if "INSERT INTO analytics_premarket_log" in s:
            return ([], [])
        return ([], [])

    return fake_sql


class TestCriticalFixes(unittest.TestCase):
    def _run_with_mocks(self, fake_sql, footprint_override=None):
        env = {
            "TURSO_DATABASE_URL": "https://example.turso.io",
            "TURSO_AUTH_TOKEN": "tok",
        }
        buf = io.StringIO()
        patches = [
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "execute_turso_sql", side_effect=fake_sql),
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 1000,
                "cost_basis": 915.0,
                "pnl_status": "Profit",
                "z_score": 0.5,
                "z_desc": "Normal",
                "divergence_text": "Neutral",
                "history_days": 60,
            }),
            patch.object(pmr, "compute_intraday_rv", return_value={
                "bar_count": 0,
                "rv_annualized": None,
                "iv_rv_spread": None,
                "is_valid_rv": False,
                "vol_regime_desc": "",
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "compute_volume_profile", return_value={
                "poc": None,
                "vah": None,
                "val": None,
                "valid_days": 0,
                "warmup_days": 0,
                "confluence_text": "",
            }),
            patch.object(pmr, "analyze_late_session_flow", return_value={
                "has_data": False,
                "late_fut_delta": None,
                "late_basis_close": None,
                "late_basis_delta": None,
                "late_session_desc": "",
            }),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6,
                "skew_25d": 1.0,
                "p_iv_pct": 15.0,
                "c_iv_pct": 14.0,
                "skew_desc": "",
                "daily_breakeven_move": 7.5,
                "theta_gamma_ratio": 25.0,
                "dealer_vanna": 10.0,
                "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", return_value=os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")),
        ]
        if footprint_override is not None:
            patches.append(patch.object(pmr, "analyze_options_footprint", return_value=footprint_override))
        else:
            patches.append(patch.object(pmr, "analyze_options_footprint", return_value={
                "foreign_call_net": 0,
                "foreign_put_net": 0,
                "top_call_strike": None,
                "top_call_doi": 0,
                "top_call_div": None,
                "call_intent": "ไม่มีการเปลี่ยนแปลง OI ที่มีนัยสำคัญ",
                "top_put_strike": None,
                "top_put_doi": 0,
                "top_put_div": None,
                "put_intent": "ไม่มีการเปลี่ยนแปลง OI ที่มีนัยสำคัญ",
            }))

        with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], patches[8], patches[9], patches[10]:
            with redirect_stdout(buf):
                pmr.run_premarket_radar(force=True, no_telegram=True, test_mode=False)
        return buf.getvalue()

    def test_critical_1_none_div_does_not_crash_formatting(self):
        fp = {
            "foreign_call_net": 100,
            "foreign_put_net": -50,
            "top_call_strike": 940.0,
            "top_call_doi": 300,
            "top_call_div": None,
            "call_intent": "IV เปลี่ยนไม่ได้ (ข้อมูลไม่พอ) — งดสรุปเจตนา",
            "top_put_strike": 900.0,
            "top_put_doi": 250,
            "top_put_div": None,
            "put_intent": "IV เปลี่ยนไม่ได้ (ข้อมูลไม่พอ) — งดสรุปเจตนา",
            "div_threshold": 0.5,
        }
        out = self._run_with_mocks(_make_sql_mock(), footprint_override=fp)
        self.assertIn("Strike 940 (ΔOI: +300, ΔIV: N/A)", out)
        self.assertIn("Strike 900 (ΔOI: +250, ΔIV: N/A)", out)

    def test_critical_2_null_settlement_price_skipped_and_all_null_exits(self):
        # One NULL settlement_price row is skipped while valid rows still succeed
        futures_rows = [
            ["S50Z26", 920.0, 10000, 200000],
            ["S50H27", None, 2000, 50000],
        ]
        out = self._run_with_mocks(_make_sql_mock(futures_rows=futures_rows))
        self.assertIn("Skipping futures series S50H27", out)

        # All quarterly rows having NULL settlement_price exits cleanly with code 1
        all_null_futures = [["S50Z26", None, 10000, 200000]]
        with self.assertRaises(SystemExit) as ctx:
            self._run_with_mocks(_make_sql_mock(futures_rows=all_null_futures))
        self.assertEqual(ctx.exception.code, 1)

    def test_critical_2_defensive_short_series_matching(self):
        # eod_options_series uses short series "Z26" instead of "S50Z26"
        options_rows = [
            ["S50Z26C900", "Z26", "C", 900.0, 28.0, 1500, 100],
            ["S50Z26P900", "Z26", "P", 900.0, 8.0, 2000, 120],
            ["S50Z26C920", "Z26", "C", 920.0, 14.0, 2500, 200],
            ["S50Z26P920", "Z26", "P", 920.0, 14.0, 2200, 180],
        ]
        out = self._run_with_mocks(_make_sql_mock(options_rows=options_rows))
        self.assertIn("PRE-MARKET QUANT RADAR COMPLETED SUCCESSFULLY", out)

    def test_critical_2_empty_front_opts_fails_loudly(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run_with_mocks(_make_sql_mock(options_rows=[]))
        self.assertEqual(ctx.exception.code, 1)

    def test_critical_2_all_unsolvable_iv_fails_loudly(self):
        # All strikes have settlement_price=0.0 so IV cannot be solved -> gex_records empty
        options_rows = [
            ["S50Z26C920", "S50Z26", "C", 920.0, 0.0, 2500, 200],
            ["S50Z26P920", "S50Z26", "P", 920.0, None, 2200, 180],
        ]
        with self.assertRaises(SystemExit) as ctx:
            self._run_with_mocks(_make_sql_mock(options_rows=options_rows))
        self.assertEqual(ctx.exception.code, 1)

    def test_expiry_day_zero_iv_rolls_forward_to_next_series(self):
        # 2026-12-29 is S50Z26 expiry (DTE=0): S50Z26 has 0 solvable IVs, S50H27 is active & solvable
        base_mock = _make_sql_mock(
            futures_rows=[
                ["S50Z26", 920.0, 5000, 10000],
                ["S50H27", 915.0, 40000, 250000],
            ],
            options_rows=[
                ["S50Z26C920", "S50Z26", "C", 920.0, 0.0, 1500, 10],
                ["S50Z26P920", "S50Z26", "P", 920.0, 0.0, 1200, 10],
                ["S50H27C900", "S50H27", "C", 900.0, 32.0, 3000, 200],
                ["S50H27P900", "S50H27", "P", 900.0, 15.0, 3500, 250],
                ["S50H27C920", "S50H27", "C", 920.0, 20.0, 4000, 300],
                ["S50H27P920", "S50H27", "P", 920.0, 24.0, 3800, 280],
            ],
        )

        def expiry_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "MAX(trade_date)" in s:
                return (["max_d"], [["2026-12-29"]])
            if "DISTINCT trade_date" in s:
                return (["trade_date"], [["2026-12-29"], ["2026-12-28"]])
            if "FROM eod_thor_rates" in s:
                return (["trade_date", "thor_rate", "thor_1m_avg", "thor_3m_avg", "thor_6m_avg"],
                        [["2026-12-29", 1.5, 1.5, 1.5, 1.5]])
            return base_mock(url, tok, sql, args, **kwargs)

        out = self._run_with_mocks(expiry_sql)
        self.assertIn("Rolling active analysis forward to S50H27", out)
        self.assertIn("PRE-MARKET QUANT RADAR COMPLETED SUCCESSFULLY", out)

    def test_expiry_day_zero_iv_without_next_iv_degrades_gracefully(self):
        # 2026-12-29 is S50Z26 expiry (DTE=0): neither S50Z26 nor S50H27 has solvable IV
        base_mock = _make_sql_mock(
            futures_rows=[
                ["S50Z26", 920.0, 5000, 10000],
            ],
            options_rows=[
                ["S50Z26C920", "S50Z26", "C", 920.0, 0.0, 1500, 10],
                ["S50Z26P920", "S50Z26", "P", 920.0, 0.0, 1200, 10],
            ],
        )

        def expiry_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "MAX(trade_date)" in s:
                return (["max_d"], [["2026-12-29"]])
            if "DISTINCT trade_date" in s:
                return (["trade_date"], [["2026-12-29"], ["2026-12-28"]])
            if "FROM eod_thor_rates" in s:
                return (["trade_date", "thor_rate", "thor_1m_avg", "thor_3m_avg", "thor_6m_avg"],
                        [["2026-12-29", 1.5, 1.5, 1.5, 1.5]])
            return base_mock(url, tok, sql, args, **kwargs)

        out = self._run_with_mocks(expiry_sql)
        self.assertIn("Continuing with neutral GEX and OI-only walls", out)
        self.assertIn("PRE-MARKET QUANT RADAR COMPLETED SUCCESSFULLY", out)


if __name__ == "__main__":
    unittest.main()
