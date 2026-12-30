import sqlite3
import unittest
from unittest.mock import patch

import pre_market_radar as pmr


class TestSqlIndexesAndQueryPlans(unittest.TestCase):
    def test_init_analytics_tables_creates_daily_vp_sym_date_index(self):
        executed = []

        def _fake_sql(_url, _token, sql, params=None):
            executed.append(sql)
            return [], []

        with patch.object(pmr, "execute_turso_sql", side_effect=_fake_sql):
            pmr.init_analytics_tables("https://example.invalid", "dummy")

        self.assertTrue(
            any(
                "CREATE INDEX IF NOT EXISTS idx_daily_vp_sym_date ON daily_futures_volume_profile(symbol, trade_date);" in s
                for s in executed
            ),
            f"Expected idx_daily_vp_sym_date DDL in init_analytics_tables, got: {executed}",
        )

    def test_explain_query_plan_uses_composite_indexes(self):
        conn = sqlite3.connect(":memory:")
        try:
            conn.executescript(
                """
                CREATE TABLE daily_futures_volume_profile (
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    bar_count INTEGER NOT NULL,
                    minute_count INTEGER,
                    max_captured_at_bkk TEXT NOT NULL,
                    fingerprint TEXT,
                    profile_json TEXT NOT NULL,
                    updated_at_bkk TEXT,
                    PRIMARY KEY (trade_date, symbol)
                );
                CREATE INDEX idx_daily_vp_sym_date
                    ON daily_futures_volume_profile(symbol, trade_date);

                CREATE TABLE eod_futures_series (
                    trade_date TEXT NOT NULL,
                    series TEXT NOT NULL,
                    open REAL, high REAL, low REAL, close REAL, settlement_price REAL,
                    chg REAL, pct_chg REAL, volume INTEGER, oi INTEGER,
                    PRIMARY KEY (trade_date, series)
                );
                CREATE INDEX idx_eod_futures_series_ser_date
                    ON eod_futures_series(series, trade_date);

                CREATE TABLE eod_options_greeks (
                    trade_date TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    series TEXT NOT NULL,
                    option_type TEXT NOT NULL,
                    strike REAL NOT NULL,
                    underlying_futures TEXT NOT NULL,
                    dte INTEGER NOT NULL,
                    iv REAL,
                    PRIMARY KEY (trade_date, symbol)
                );
                CREATE INDEX idx_eod_options_greeks_date_ser
                    ON eod_options_greeks(trade_date, series);
                CREATE INDEX idx_eod_options_greeks_date_und
                    ON eod_options_greeks(trade_date, underlying_futures);
                """
            )

            # 1) daily_futures_volume_profile: composite seek + no temp sort
            vp_plan = " | ".join(
                row[3]
                for row in conn.execute(
                    "EXPLAIN QUERY PLAN "
                    "SELECT trade_date, bar_count FROM daily_futures_volume_profile "
                    "WHERE symbol = ? AND trade_date >= ? AND trade_date < ? "
                    "ORDER BY trade_date DESC LIMIT ?;",
                    ("S50H27", "2026-11-01", "2026-12-30", 20),
                ).fetchall()
            )
            self.assertIn("idx_daily_vp_sym_date", vp_plan)
            self.assertNotIn("TEMP B-TREE", vp_plan)

            # 2) eod_futures_series: range predicate uses idx_eod_futures_series_ser_date
            fut_plan = " | ".join(
                row[3]
                for row in conn.execute(
                    "EXPLAIN QUERY PLAN "
                    "SELECT trade_date, series, settlement_price FROM eod_futures_series "
                    "WHERE series >= 'S50' AND series < 'S51' AND trade_date >= ? "
                    "ORDER BY trade_date ASC;",
                    ("2026-08-01",),
                ).fetchall()
            )
            self.assertIn("idx_eod_futures_series_ser_date", fut_plan)

            # 3) eod_options_greeks: uses composite index seek on trade_date (never full SCAN)
            grk_plan = " | ".join(
                row[3]
                for row in conn.execute(
                    "EXPLAIN QUERY PLAN "
                    "SELECT symbol, iv FROM eod_options_greeks "
                    "WHERE trade_date = ? AND (underlying_futures = ? OR series = ?) AND iv IS NOT NULL;",
                    ("2026-12-29", "S50H27", "S50H27"),
                ).fetchall()
            )
            self.assertIn("SEARCH eod_options_greeks USING INDEX idx_eod_options_greeks_date_und", grk_plan)
            self.assertNotIn("SCAN ", grk_plan)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
