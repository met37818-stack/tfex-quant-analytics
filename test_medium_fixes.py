"""Unit tests for Phase 3 (Medium #7-#11) fixes in pre_market_radar.py."""

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pre_market_radar as pmr
from test_critical_fixes import _make_sql_mock
from test_playbook_honesty import _playbook


class TestMediumFixes(unittest.TestCase):
    def test_medium_7_playbook_enforces_4096_char_limit(self):
        long_regime = "New Long " + ("X" * 4200)
        msg = _playbook(flow_regime=long_regime)
        self.assertLessEqual(len(msg), pmr.TELEGRAM_LIMIT)
        self.assertIn(pmr.TRUNCATION_NOTICE, msg)

    def test_medium_8_volume_profile_no_symbol_mismatch_and_no_none_spike(self):
        # Empty counts for front_series must NOT fall back to symbol-unfiltered query
        queries = []

        def empty_sql(url, tok, sql, args=None, **kwargs):
            queries.append(" ".join(sql.split()))
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=empty_sql):
            res = pmr.compute_volume_profile("http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0)
        self.assertEqual(res["warmup_days"], 0)
        self.assertIsNone(res["poc"])
        self.assertEqual(len(queries), 2)
        self.assertIn("FROM daily_futures_volume_profile", queries[0])
        self.assertIn("symbol = ?", queries[0])
        self.assertIn("FROM futures_snapshots", queries[1])
        self.assertIn("AND symbol = ?", queries[1])

        # None volume row must be skipped; flat tick (delta_v=0) must not get +1.0
        bars = [
            ("2026-11-20 09:45:00", 920.0, 100.0),
            ("2026-11-20 09:46:00", 925.0, None),   # must be skipped, not reset prev_vol to 0
            ("2026-11-20 09:47:00", 921.0, 110.0),   # delta_v = 10.0 (not 110.0!)
            ("2026-11-20 09:48:00", 922.0, 110.0),   # flat tick: delta_v = 0.0 (not 1.0!)
        ] + [(f"2026-11-20 09:{49 + i:02d}:00", 920.0, 110.0) for i in range(8)]

        def bars_sql(url, tok, sql, args=None, **kwargs):
            if "GROUP BY dt" in sql:
                return (["dt", "cnt"], [["2026-11-20", 12]])
            return (["captured_at_bkk", "last", "volume"], bars)

        with patch.object(pmr, "execute_turso_sql", side_effect=bars_sql):
            res2 = pmr.compute_volume_profile("http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0)
        # 920.0 has 100.0 volume, 921.0 has 10.0, 925.0 skipped, 922.0 has 0.0 -> POC must be 920.0
        self.assertEqual(res2["poc"], 920.0)

    def test_medium_9_late_session_nearest_spot_within_window_and_absent_returns_none(self):
        # Spot timestamps differ by 12 seconds from futures timestamps -> still matches within 60s
        def near_sql(url, tok, sql, args=None):
            if "futures_snapshots" in sql:
                return (["captured_at_bkk", "last"], [("2026-11-20 16:30:00", 920.0), ("2026-11-20 16:54:00", 922.0)])
            return (["captured_at_bkk", "last"], [("2026-11-20 16:30:12", 918.0), ("2026-11-20 16:53:50", 919.0)])

        with patch.object(pmr, "execute_turso_sql", side_effect=near_sql):
            res = pmr.analyze_late_session_flow("http://x", "t", "2026-11-20", "S50Z26", 500)
        self.assertTrue(res["has_data"])
        self.assertAlmostEqual(res["late_basis_close"], 3.0)
        self.assertAlmostEqual(res["late_basis_delta"], 1.0)

        # Spot absent -> must NOT silently report basis = 0.0
        def no_spot_sql(url, tok, sql, args=None):
            if "futures_snapshots" in sql:
                return (["captured_at_bkk", "last"], [("2026-11-20 16:30:00", 920.0), ("2026-11-20 16:54:00", 922.0)])
            return (["captured_at_bkk", "last"], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=no_spot_sql):
            res_empty = pmr.analyze_late_session_flow("http://x", "t", "2026-11-20", "S50Z26", 500)
        self.assertFalse(res_empty["has_data"])
        self.assertIsNone(res_empty["late_basis_close"])
        self.assertIsNone(res_empty["late_basis_delta"])

    def test_medium_10_utc_iso_timestamps_and_bounded_prev_lookback_and_missing_investor_types(self):
        # 02:45:00Z in UTC == 09:45:00 BKK
        buckets = pmr._extract_observed_1min_buckets(
            [("2026-11-20T02:45:00Z", 920.0), ("2026-11-20T16:55:00+07:00", 925.0)],
            "2026-11-20",
        )
        self.assertIn("2026-11-20 09:45:00", buckets)
        self.assertIn("2026-11-20 16:54:00", buckets)

        # sql_prev must have lower bound captured_at_bkk >= ?
        ticks = [(f"2026-11-20 09:{45 + i:02d}:00", 920.0 + i * 0.1) for i in range(12)]
        seen_prev_sql = []

        def rv_sql(url, tok, sql, args=None):
            if "ORDER BY captured_at_bkk DESC LIMIT 1" in sql:
                seen_prev_sql.append((" ".join(sql.split()), args))
                return (["last"], [[919.5]])
            return (["captured_at_bkk", "last"], ticks)

        with patch.object(pmr, "execute_turso_sql", side_effect=rv_sql):
            pmr.compute_intraday_rv("http://x", "t", "2026-11-20", "S50Z26", 0.15)
        self.assertEqual(len(seen_prev_sql), 1)
        self.assertIn("captured_at_bkk >= ?", seen_prev_sql[0][0])
        self.assertEqual(seen_prev_sql[0][1][1], "2026-11-13 00:00:00")

        # Missing eod_investor_types for t_0 must fail loudly
        base_sql = _make_sql_mock()

        def missing_inv_sql(url, tok, sql, args=None):
            if "eod_investor_types" in sql:
                return (["category", "foreign_net", "inst_net", "local_net"], [])
            return base_sql(url, tok, sql, args)

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "init_analytics_tables"),
            patch.object(pmr, "execute_turso_sql", side_effect=missing_inv_sql),
        ):
            with self.assertRaises(SystemExit) as ctx:
                with redirect_stdout(io.StringIO()):
                    pmr.run_premarket_radar(force=True, no_telegram=True, test_mode=False)
            self.assertEqual(ctx.exception.code, 1)

    def test_medium_11_foreign_footprint_highest_oi_fallback_and_confluent_nonzero_price(self):
        # 5 days with identical price (price_diff == 0.0) and positive flow must NOT be "Confluent"
        inv_rows = [
            ["2026-11-20", 100],
            ["2026-11-19", 100],
            ["2026-11-18", 100],
            ["2026-11-17", 100],
            ["2026-11-16", 100],
            ["2026-11-13", 100],  # no price in px_dict -> must be skipped, not defaulted to futures_ref
        ]
        px_rows = [
            ["2026-11-20", 920.0],
            ["2026-11-19", 920.0],
            ["2026-11-18", 920.0],
            ["2026-11-17", 920.0],
        ]
        # Fallback ordered by trade_date DESC, oi DESC -> 920.0 (oi=50000) beats 900.0 (oi=100)
        fb_rows = [
            ["2026-11-16", 920.0, 50000],
            ["2026-11-16", 900.0, 100],
        ]
        fb_sql_seen = []

        def fp_sql(url, tok, sql, args=None):
            if "eod_investor_types" in sql:
                return (["trade_date", "foreign_net"], inv_rows)
            if "WHERE series = ?" in sql:
                return (["trade_date", "settlement_price"], px_rows)
            fb_sql_seen.append(" ".join(sql.split()))
            return (["trade_date", "settlement_price", "oi"], fb_rows)

        with patch.object(pmr, "execute_turso_sql", side_effect=fp_sql):
            res = pmr.analyze_foreign_footprint("http://x", "t", "2026-11-20", "S50Z26", 999.0, lookback_days=60)

        self.assertIn("ORDER BY trade_date DESC, oi DESC", fb_sql_seen[0])
        self.assertNotIn("GROUP BY trade_date", fb_sql_seen[0])
        self.assertEqual(res["history_days"], 5)  # 2026-11-13 skipped instead of using 999.0
        self.assertNotIn("Confluent", res["divergence_text"])


if __name__ == "__main__":
    unittest.main()
