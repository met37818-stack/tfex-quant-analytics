"""Unit tests for Turso query reduction, in-run caching, and daily_futures_volume_profile cache."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import pre_market_radar as pmr
from test_critical_fixes import _make_sql_mock


class TestDailyVolumeProfileCache(unittest.TestCase):
    def test_date_discovery_has_45_day_lower_bound(self):
        seen_sql = []

        def capture_sql(url, tok, sql, args=None, **kwargs):
            seen_sql.append((" ".join(sql.split()), args, kwargs))
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=capture_sql):
            pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0
            )

        self.assertEqual(len(seen_sql), 2)
        cache_sql, cache_args, _ = seen_sql[0]
        self.assertIn("FROM daily_futures_volume_profile", cache_sql)
        self.assertEqual(cache_args[0], "S50Z26")
        self.assertEqual(cache_args[1], "2026-10-06")
        self.assertEqual(cache_args[2], "2026-11-20")

        sql, args, kwargs = seen_sql[1]
        self.assertIn("captured_at_bkk >= ?", sql)
        self.assertIn("captured_at_bkk <= ?", sql)
        self.assertIn("AND symbol = ?", sql)
        # 2026-11-20 - 45 days = 2026-10-06 (cold cache fallback)
        self.assertEqual(args[0], "2026-10-06")
        self.assertEqual(args[1], "2026-11-20 23:59:59")
        self.assertEqual(args[2], "S50Z26")
        self.assertEqual(kwargs.get("max_attempts"), 1)

    def test_steady_state_cache_first_skips_45d_futures_scan(self):
        # When daily_futures_volume_profile already has cached dates,
        # sql_counts on futures_snapshots must start at the most recent cached date (t_minus_1),
        # NOT 45 days back, and exclude t_0 (< target_date) when t0_bars is supplied.
        import datetime

        target_date = "2026-11-20"
        prior_dates = [
            (datetime.date(2026, 10, 25) + datetime.timedelta(days=i)).isoformat()
            for i in range(19)
        ]
        t_minus_1 = prior_dates[-1]  # 2026-11-12
        day_json = json.dumps({"920.0": 1000.0})
        t_minus_1_bars = [
            (f"{t_minus_1} 09:{45 + i:02d}:00", 920.0, 100.0 + i * 10.0)
            for i in range(10)
        ]
        t_minus_1_fp = pmr._format_vp_fingerprint(
            sum(b[2] for b in t_minus_1_bars),
            sum(b[1] for b in t_minus_1_bars),
        )
        t_minus_1_json = json.dumps({str(k): v for k, v in pmr._aggregate_volume_profile_day(t_minus_1_bars).items()})
        t0_bars = [
            (f"{target_date} 09:{45 + i:02d}:00", 921.0, 50.0 + i * 10.0)
            for i in range(10)
        ]

        seen_counts = []

        def steady_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "FROM daily_futures_volume_profile" in s:
                rows = [
                    [dt, 350, f"{dt} 16:55:00", day_json, "fp"]
                    for dt in prior_dates[:-1]
                ]
                rows.append([
                    t_minus_1,
                    10,
                    f"{t_minus_1} 09:54:00",
                    t_minus_1_json,
                    t_minus_1_fp,
                ])
                return (["trade_date", "bar_count", "max_captured_at_bkk", "profile_json", "fingerprint"], rows)
            if "GROUP BY dt" in s:
                seen_counts.append((s, args, kwargs))
                return (
                    ["dt", "cnt", "raw_count", "max_ts", "sum_vol", "sum_last"],
                    [
                        [t_minus_1, 10, 10, f"{t_minus_1} 09:54:00", sum(b[2] for b in t_minus_1_bars), sum(b[1] for b in t_minus_1_bars)],
                    ],
                )
            if "FROM futures_snapshots" in s:
                raise AssertionError("Should not scan futures_snapshots bars on steady-state cache hit!")
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=steady_sql):
            res = pmr.compute_volume_profile(
                "http://x", "t", target_date, "S50Z26", {}, 940.0, 900.0, 920.0,
                lookback_days=20, t0_bars=t0_bars,
            )

        self.assertEqual(len(seen_counts), 1)
        counts_sql, counts_args, counts_kwargs = seen_counts[0]
        # Bounded to [t_minus_1, target_date) when t0_bars is supplied, NOT 45 days ago
        self.assertIn("captured_at_bkk < ?", counts_sql)
        self.assertEqual(counts_args[0], t_minus_1)
        self.assertEqual(counts_args[1], target_date)
        self.assertEqual(counts_kwargs.get("max_attempts"), 1)
        self.assertEqual(res["warmup_days"], 20)
        self.assertEqual(res["valid_days"], 18)
        self.assertEqual(res["poc"], 920.0)

    def test_cache_hit_skips_bar_fetch_and_matches_uncached_result(self):
        day1_bars = [
            (f"2026-11-19 09:{45 + i:02d}:00", 920.0 if i < 6 else 921.2, 100.0 + i * 25.0)
            for i in range(10)
        ]
        day2_bars = [
            (f"2026-11-20 09:{45 + i:02d}:00", 920.0 if i < 7 else 922.5, 50.0 + i * 30.0)
            for i in range(10)
        ]

        # 1. Uncached baseline run
        def uncached_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "GROUP BY dt" in s:
                return (
                    ["dt", "cnt", "raw_count", "max_ts"],
                    [
                        ["2026-11-20", 10, 10, "2026-11-20 09:54:00"],
                        ["2026-11-19", 10, 10, "2026-11-19 09:54:00"],
                    ],
                )
            if "FROM daily_futures_volume_profile" in s:
                return ([], [])
            if "FROM futures_snapshots" in s:
                return (["captured_at_bkk", "last", "volume"], day1_bars + day2_bars)
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=uncached_sql):
            baseline = pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0
            )

        # 2. Cached run: day1 in cache with matching (10, max_ts), t_0 passed via t0_bars
        day1_prof = pmr._aggregate_volume_profile_day(day1_bars)
        day1_json = json.dumps({str(k): v for k, v in sorted(day1_prof.items())})
        # Even if cache has a stale entry for t_0, t_0 MUST be recomputed from t0_bars
        stale_t0_json = json.dumps({"999.0": 999999.0})
        cached_queries = []

        def cached_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            cached_queries.append((s, args))
            if "GROUP BY dt" in s:
                return (
                    ["dt", "cnt", "raw_count", "max_ts"],
                    [
                        ["2026-11-19", 10, 10, "2026-11-19 09:54:00"],
                    ],
                )
            if "FROM daily_futures_volume_profile" in s:
                return (
                    ["trade_date", "bar_count", "max_captured_at_bkk", "profile_json"],
                    [
                        ["2026-11-19", 10, "2026-11-19 09:54:00", day1_json],
                        ["2026-11-20", 10, "2026-11-20 09:54:00", stale_t0_json],
                    ],
                )
            if "FROM futures_snapshots" in s:
                raise AssertionError("Should not query futures_snapshots bars on full cache + t0_bars hit!")
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=cached_sql):
            cached_res = pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0,
                t0_bars=day2_bars,
            )

        self.assertEqual(cached_res["poc"], baseline["poc"])
        self.assertEqual(cached_res["vah"], baseline["vah"])
        self.assertEqual(cached_res["val"], baseline["val"])
        self.assertEqual(cached_res["warmup_days"], 2)
        # Only discovery + cache SELECT + t_0 UPSERT
        self.assertEqual(len(cached_queries), 3)

    def test_cache_invalidation_on_new_or_backfilled_bars(self):
        # 2026-11-18 is fresh (hit), 2026-11-19 had new bars backfilled (bar_count 10 -> 12)
        day18_bars = [
            (f"2026-11-18 09:{45 + i:02d}:00", 918.0, 100.0 + i * 10.0)
            for i in range(10)
        ]
        day19_bars_new = [
            (f"2026-11-19 09:{45 + i:02d}:00", 925.0, 200.0 + i * 50.0)
            for i in range(12)
        ]
        day20_bars = [
            (f"2026-11-20 09:{45 + i:02d}:00", 920.0, 50.0 + i * 5.0)
            for i in range(10)
        ]

        day18_json = json.dumps({str(k): v for k, v in pmr._aggregate_volume_profile_day(day18_bars).items()})
        day19_stale_json = json.dumps({"910.0": 5000.0})

        fetched_bar_args = []
        fetched_bar_kwargs = []
        upserts = []

        def invalidation_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "GROUP BY dt" in s:
                return (
                    ["dt", "cnt", "raw_count", "max_ts"],
                    [
                        ["2026-11-19", 12, 12, "2026-11-19 09:56:00"],
                        ["2026-11-18", 10, 10, "2026-11-18 09:54:00"],
                    ],
                )
            if "FROM daily_futures_volume_profile" in s:
                return (
                    ["trade_date", "bar_count", "max_captured_at_bkk", "profile_json"],
                    [
                        ["2026-11-18", 10, "2026-11-18 09:54:00", day18_json],
                        ["2026-11-19", 10, "2026-11-19 09:54:00", day19_stale_json],
                    ],
                )
            if "FROM futures_snapshots" in s:
                fetched_bar_args.append(args)
                fetched_bar_kwargs.append(kwargs)
                return (["captured_at_bkk", "last", "volume"], day19_bars_new)
            if "INSERT INTO daily_futures_volume_profile" in s:
                upserts.append(args)
                return ([], [])
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=invalidation_sql):
            res = pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0,
                t0_bars=day20_bars,
            )

        # Only 2026-11-19 should be fetched from futures_snapshots with max_attempts=1!
        self.assertEqual(len(fetched_bar_args), 1)
        self.assertEqual(fetched_bar_args[0], ["S50Z26", "2026-11-19", "2026-11-20"])
        self.assertEqual(fetched_bar_kwargs[0].get("max_attempts"), 1)
        # POC must reflect 925.0 from newly backfilled 2026-11-19, NOT stale 910.0
        self.assertEqual(res["poc"], 925.0)
        # Upsert must persist both 2026-11-19 (recomputed) and 2026-11-20 (t_0)
        self.assertEqual(len(upserts), 1)
        upserted_dates = {upserts[0][0], upserts[0][8]}
        self.assertEqual(upserted_dates, {"2026-11-19", "2026-11-20"})

    def test_cache_invalidation_on_inplace_last_or_volume_update(self):
        # 2026-11-18 has matching fingerprint (hit); 2026-11-19 has same COUNT(*) and MAX(captured_at_bkk)
        # but in-place updated last/volume -> fingerprint mismatch must invalidate cache!
        day18_bars = [
            (f"2026-11-18 09:{45 + i:02d}:00", 918.0, 100.0 + i * 10.0)
            for i in range(10)
        ]
        day19_bars_old = [
            (f"2026-11-19 09:{45 + i:02d}:00", 912.0, 100.0 + i * 10.0)
            for i in range(10)
        ]
        day19_bars_updated = [
            (f"2026-11-19 09:{45 + i:02d}:00", 928.0, 200.0 + i * 50.0)
            for i in range(10)
        ]
        day20_bars = [
            (f"2026-11-20 09:{45 + i:02d}:00", 920.0, 50.0 + i * 5.0)
            for i in range(10)
        ]

        fp18 = pmr._format_vp_fingerprint(sum(b[2] for b in day18_bars), sum(b[1] for b in day18_bars))
        fp19_old = pmr._format_vp_fingerprint(sum(b[2] for b in day19_bars_old), sum(b[1] for b in day19_bars_old))
        sum_vol_19_new = sum(b[2] for b in day19_bars_updated)
        sum_last_19_new = sum(b[1] for b in day19_bars_updated)
        fp19_new = pmr._format_vp_fingerprint(sum_vol_19_new, sum_last_19_new)
        fp20 = pmr._format_vp_fingerprint(sum(b[2] for b in day20_bars), sum(b[1] for b in day20_bars))

        day18_json = json.dumps({str(k): v for k, v in pmr._aggregate_volume_profile_day(day18_bars).items()})
        day19_old_json = json.dumps({str(k): v for k, v in pmr._aggregate_volume_profile_day(day19_bars_old).items()})

        fetched_bar_args = []
        upserts = []

        def inplace_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "GROUP BY dt" in s:
                return (
                    ["dt", "cnt", "raw_count", "max_ts", "sum_vol", "sum_last"],
                    [
                        ["2026-11-19", 10, 10, "2026-11-19 09:54:00", sum_vol_19_new, sum_last_19_new],
                        ["2026-11-18", 10, 10, "2026-11-18 09:54:00", sum(b[2] for b in day18_bars), sum(b[1] for b in day18_bars)],
                    ],
                )
            if "FROM daily_futures_volume_profile" in s:
                return (
                    ["trade_date", "bar_count", "max_captured_at_bkk", "profile_json", "fingerprint"],
                    [
                        ["2026-11-18", 10, "2026-11-18 09:54:00", day18_json, fp18],
                        ["2026-11-19", 10, "2026-11-19 09:54:00", day19_old_json, fp19_old],
                    ],
                )
            if "FROM futures_snapshots" in s:
                fetched_bar_args.append(args)
                return (["captured_at_bkk", "last", "volume"], day19_bars_updated)
            if "INSERT INTO daily_futures_volume_profile" in s:
                upserts.append(args)
                return ([], [])
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=inplace_sql):
            res = pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0,
                t0_bars=day20_bars,
            )

        # Only 2026-11-19 should be re-fetched even though bar_count and max_ts matched!
        self.assertEqual(len(fetched_bar_args), 1)
        self.assertEqual(fetched_bar_args[0], ["S50Z26", "2026-11-19", "2026-11-20"])
        self.assertEqual(res["poc"], 928.0)
        # Upsert must persist updated fingerprint for 2026-11-19 and t_0 fingerprint for 2026-11-20
        self.assertEqual(len(upserts), 1)
        upserted_fps = {upserts[0][i]: upserts[0][i + 5] for i in range(0, len(upserts[0]), 8)}
        self.assertEqual(upserted_fps, {"2026-11-19": fp19_new, "2026-11-20": fp20})

    def test_qta09_partial_post_roll_cache_anchors_counts_start_to_latest_cached(self):
        # Post-roll: only 2 cached dates (< lookback_days - 1). counts_start MUST still
        # anchor to cached_dates[-1] (2026-11-19) instead of falling back 45 days.
        day18_json = json.dumps({"918.0": 500.0})
        day19_json = json.dumps({"919.0": 500.0})
        t0_bars = [
            (f"2026-11-20 09:{45 + i:02d}:00", 920.0, 100.0 + i * 20.0)
            for i in range(10)
        ]
        seen_counts = []

        def partial_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "FROM daily_futures_volume_profile" in s:
                return (
                    ["trade_date", "bar_count", "max_captured_at_bkk", "profile_json", "fingerprint"],
                    [
                        ["2026-11-19", 350, "2026-11-19 16:55:00", day19_json, "fp19"],
                        ["2026-11-18", 350, "2026-11-18 16:55:00", day18_json, "fp18"],
                    ],
                )
            if "GROUP BY dt" in s:
                seen_counts.append((s, args, kwargs))
                return (
                    ["dt", "cnt", "raw_count", "max_ts", "sum_vol", "sum_last"],
                    [["2026-11-19", 350, 350, "2026-11-19 16:55:00", 500.0, 919.0]],
                )
            if "FROM futures_snapshots" in s:
                # 2026-11-19 fingerprint mismatch will fetch only 2026-11-19
                return (
                    ["captured_at_bkk", "last", "volume"],
                    [(f"2026-11-19 09:{45 + i:02d}:00", 919.0, 50.0 + i * 10.0) for i in range(10)],
                )
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=partial_sql):
            res = pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0,
                lookback_days=20, t0_bars=t0_bars,
            )

        self.assertEqual(len(seen_counts), 1)
        sql_c, args_c, kw_c = seen_counts[0]
        self.assertIn("captured_at_bkk < ?", sql_c)
        self.assertEqual(args_c[0], "2026-11-19")
        self.assertEqual(args_c[1], "2026-11-20")
        self.assertEqual(kw_c.get("max_attempts"), 1)
        self.assertEqual(res["warmup_days"], 3)

    def test_qta04_multi_range_uses_batched_pipeline_without_or(self):
        # Two non-contiguous missed dates (2026-11-16 and 2026-11-19) must NOT emit
        # a multi-range OR query; they must batch per-range seeks via execute_turso_pipeline
        # with max_attempts=1.
        day16_bars = [
            (f"2026-11-16 09:{45 + i:02d}:00", 916.0, 100.0 + i * 10.0)
            for i in range(10)
        ]
        day19_bars = [
            (f"2026-11-19 09:{45 + i:02d}:00", 924.0, 200.0 + i * 50.0)
            for i in range(10)
        ]

        def _make_turso_result(rows):
            return {
                "type": "ok",
                "response": {
                    "result": {
                        "cols": [{"name": "captured_at_bkk"}, {"name": "last"}, {"name": "volume"}],
                        "rows": [
                            [
                                {"type": "text", "value": r[0]},
                                {"type": "float", "value": r[1]},
                                {"type": "float", "value": r[2]},
                            ]
                            for r in rows
                        ],
                    }
                },
            }

        pipeline_calls = []

        def fake_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            if "FROM daily_futures_volume_profile" in s:
                return ([], [])
            if "GROUP BY dt" in s:
                return (
                    ["dt", "cnt", "raw_count", "max_ts", "sum_vol", "sum_last"],
                    [
                        ["2026-11-19", 10, 10, "2026-11-19 09:54:00", sum(b[2] for b in day19_bars), sum(b[1] for b in day19_bars)],
                        ["2026-11-16", 10, 10, "2026-11-16 09:54:00", sum(b[2] for b in day16_bars), sum(b[1] for b in day16_bars)],
                    ],
                )
            if "FROM futures_snapshots" in s:
                raise AssertionError("Multi-range fetch must use execute_turso_pipeline, not execute_turso_sql!")
            return ([], [])

        def fake_pipeline(url, tok, requests_list=None, **kwargs):
            pipeline_calls.append((requests_list, kwargs))
            return [
                _make_turso_result(day16_bars),
                _make_turso_result(day19_bars),
                {"type": "ok", "response": {"type": "close"}},
            ]

        with (
            patch.object(pmr, "execute_turso_sql", side_effect=fake_sql),
            patch.object(pmr, "execute_turso_pipeline", side_effect=fake_pipeline),
        ):
            res = pmr.compute_volume_profile(
                "http://x", "t", "2026-11-20", "S50Z26", {}, 940.0, 900.0, 920.0,
            )

        self.assertEqual(len(pipeline_calls), 1)
        reqs, kw = pipeline_calls[0]
        self.assertEqual(kw.get("max_attempts"), 1)
        # 2 range execute statements + 1 close
        self.assertEqual(len(reqs), 3)
        self.assertEqual(reqs[-1]["type"], "close")
        for req, (exp_start, exp_end) in zip(reqs[:2], [("2026-11-16", "2026-11-17"), ("2026-11-19", "2026-11-20")]):
            stmt_sql = " ".join(req["stmt"]["sql"].split())
            self.assertNotIn(" OR ", stmt_sql)
            self.assertIn("WHERE symbol = ? AND captured_at_bkk >= ? AND captured_at_bkk < ?", stmt_sql)
            arg_vals = [a["value"] for a in req["stmt"]["args"]]
            self.assertEqual(arg_vals, ["S50Z26", exp_start, exp_end])
        self.assertEqual(res["poc"], 924.0)

    def test_init_analytics_tables_migrates_existing_vp_table_without_fingerprint(self):
        executed = []

        def migrate_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            executed.append(s)
            if "PRAGMA table_info(daily_futures_volume_profile)" in s:
                return (
                    ["cid", "name", "type"],
                    [[0, "trade_date", "TEXT"], [1, "symbol", "TEXT"], [2, "bar_count", "INTEGER"]],
                )
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=migrate_sql):
            pmr.init_analytics_tables("http://x", "t")

        self.assertTrue(any("ALTER TABLE daily_futures_volume_profile ADD COLUMN fingerprint TEXT" in s for s in executed))
        self.assertTrue(any("ALTER TABLE daily_futures_volume_profile ADD COLUMN minute_count INTEGER" in s for s in executed))

    def test_init_analytics_tables_migrates_minute_count_even_if_fingerprint_duplicates(self):
        executed = []

        def migrate_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            executed.append(s)
            if "PRAGMA table_info(daily_futures_volume_profile)" in s:
                return (
                    ["cid", "name", "type"],
                    [[0, "trade_date", "TEXT"], [1, "symbol", "TEXT"], [2, "bar_count", "INTEGER"]],
                )
            if "ALTER TABLE daily_futures_volume_profile ADD COLUMN fingerprint TEXT" in s:
                raise RuntimeError("duplicate column name: fingerprint")
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=migrate_sql):
            pmr.init_analytics_tables("http://x", "t")

        self.assertTrue(any("ALTER TABLE daily_futures_volume_profile ADD COLUMN minute_count INTEGER" in s for s in executed))


class TestInRunCachingAndGuard(unittest.TestCase):
    def test_duplicate_guard_skips_init_and_uses_single_session_query(self):
        queries = []

        def guarded_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            queries.append(s)
            if "SELECT DISTINCT trade_date FROM eod_futures_series" in s:
                return (["trade_date"], [["2026-11-20"], ["2026-11-19"]])
            if "SELECT sent_at_bkk FROM analytics_premarket_log" in s:
                return (["sent_at_bkk"], [["2026-11-20 08:00:00"]])
            return ([], [])

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "is_trading_day", return_value=True),
            patch.object(pmr, "init_analytics_tables") as mock_init,
            patch.object(pmr, "execute_turso_sql", side_effect=guarded_sql),
            redirect_stdout(io.StringIO()),
        ):
            pmr.run_premarket_radar(force=False, no_telegram=True, test_mode=False)

        mock_init.assert_not_called()
        self.assertEqual(len(queries), 2)
        self.assertIn("SELECT DISTINCT trade_date FROM eod_futures_series", queries[0])
        self.assertIn("SELECT sent_at_bkk FROM analytics_premarket_log", queries[1])

    def test_fresh_db_duplicate_guard_recovers_and_runs_init(self):
        base_sql = _make_sql_mock()
        seen_sql = []

        def fresh_db_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            seen_sql.append(s)
            if "SELECT sent_at_bkk FROM analytics_premarket_log" in s:
                raise RuntimeError("Turso SQL error: no such table: analytics_premarket_log")
            return base_sql(url, tok, sql, args, **kwargs)

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "is_trading_day", return_value=True),
            patch.object(pmr, "execute_turso_sql", side_effect=fresh_db_sql),
            patch.object(pmr, "init_analytics_tables", wraps=pmr.init_analytics_tables) as mock_init,
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 100, "cost_basis": 915.0, "pnl_status": "Profit",
                "z_score": 0.5, "z_desc": "Normal", "divergence_text": "Neutral", "history_days": 60,
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6, "skew_25d": 1.0, "p_iv_pct": 15.0, "c_iv_pct": 14.0, "skew_desc": "",
                "daily_breakeven_move": 7.5, "theta_gamma_ratio": 25.0, "dealer_vanna": 10.0, "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", return_value=os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")),
            redirect_stdout(io.StringIO()),
        ):
            pmr.run_premarket_radar(force=False, no_telegram=True, test_mode=False)

        mock_init.assert_called_once()
        self.assertTrue(any("CREATE TABLE IF NOT EXISTS analytics_premarket_log" in q for q in seen_sql))
        self.assertTrue(any("INSERT INTO analytics_premarket_log" in q for q in seen_sql))

    def test_in_run_caching_avoids_redundant_t0_queries(self):
        base_sql = _make_sql_mock()
        seen_sql = []
        t0_bars = [
            ("2026-11-20 09:45:00", 919.0, 100.0),
            ("2026-11-20 09:50:00", 919.5, 150.0),
            ("2026-11-20 16:30:00", 920.0, 200.0),
            ("2026-11-20 16:54:00", 922.0, 300.0),
        ] + [
            (f"2026-11-20 10:{i:02d}:00", 920.0, 160.0 + i)
            for i in range(10)
        ]

        def tracking_sql(url, tok, sql, args=None, **kwargs):
            s = " ".join(sql.split())
            seen_sql.append((s, args, kwargs))
            if "SELECT captured_at_bkk, last, volume FROM futures_snapshots" in s:
                return (["captured_at_bkk", "last", "volume"], t0_bars)
            if "SELECT captured_at_bkk, last FROM spot_snapshots" in s:
                return (
                    ["captured_at_bkk", "last"],
                    [("2026-11-20 16:30:00", 918.0), ("2026-11-20 16:54:00", 919.0)],
                )
            if "SELECT option_type, strike, settlement_price, oi FROM eod_options_series" in s:
                # Only t_minus_1 should be queried here; t_0 must come from front_opts
                self.assertEqual(args[0], "2026-11-19")
                return (["option_type", "strike", "settlement_price", "oi"], [["C", 920.0, 13.0, 2400]])
            return base_sql(url, tok, sql, args, **kwargs)

        env = {"TURSO_DATABASE_URL": "https://example.turso.io", "TURSO_AUTH_TOKEN": "tok"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(pmr, "execute_turso_sql", side_effect=tracking_sql),
            patch.object(pmr, "analyze_foreign_footprint", return_value={
                "cum_foreign_net": 100, "cost_basis": 915.0, "pnl_status": "Profit",
                "z_score": 0.5, "z_desc": "Normal", "divergence_text": "Neutral", "history_days": 60,
            }),
            patch.object(pmr, "fetch_volatility_time_series", return_value=[]),
            patch.object(pmr, "analyze_options_greeks_edge", return_value={
                "records_count": 6, "skew_25d": 1.0, "p_iv_pct": 15.0, "c_iv_pct": 14.0, "skew_desc": "",
                "daily_breakeven_move": 7.5, "theta_gamma_ratio": 25.0, "dealer_vanna": 10.0, "dealer_charm": 5.0,
            }),
            patch.object(pmr, "build_interactive_dashboard", return_value=os.path.join(tempfile.gettempdir(), "nonexistent_test_dash.html")),
            redirect_stdout(io.StringIO()),
        ):
            pmr.run_premarket_radar(force=True, no_telegram=True, test_mode=False)

        # t_0 futures_snapshots full-day fetch must happen exactly ONCE with max_attempts=1
        t0_fut_fetches = [
            (q, kw) for q, _, kw in seen_sql
            if "SELECT captured_at_bkk, last, volume FROM futures_snapshots" in q
        ]
        self.assertEqual(len(t0_fut_fetches), 1)
        self.assertEqual(t0_fut_fetches[0][1].get("max_attempts"), 1)
        # Neither compute_intraday_rv nor analyze_late_session_flow should issue 2-col futures_snapshots queries
        two_col_fut_fetches = [
            q for q, _, _ in seen_sql
            if "SELECT captured_at_bkk, last FROM futures_snapshots" in q
        ]
        self.assertEqual(len(two_col_fut_fetches), 0)
        # No standalone SELECT MAX(trade_date) FROM eod_futures_series
        self.assertFalse(any("SELECT MAX(trade_date)" in q for q, _, _ in seen_sql))
        # daily_futures_volume_profile DDL must be created by init_analytics_tables
        self.assertTrue(any("CREATE TABLE IF NOT EXISTS daily_futures_volume_profile" in q for q, _, _ in seen_sql))

    def test_helper_functions_with_in_run_args_match_db_paths(self):
        t0_bars = [
            ("2026-11-20 09:45:00", 919.0, 100.0),
            ("2026-11-20 16:30:00", 920.0, 200.0),
            ("2026-11-20 16:54:00", 922.0, 300.0),
        ]

        def spot_only_sql(url, tok, sql, args=None):
            if "futures_snapshots" in sql:
                raise AssertionError("Should not query futures_snapshots when t0_bars is passed")
            return (
                ["captured_at_bkk", "last"],
                [("2026-11-20 16:30:00", 918.0), ("2026-11-20 16:54:00", 919.0)],
            )

        with patch.object(pmr, "execute_turso_sql", side_effect=spot_only_sql):
            late = pmr.analyze_late_session_flow("http://x", "t", "2026-11-20", "S50Z26", 500, t0_bars=t0_bars)
        self.assertTrue(late["has_data"])
        self.assertAlmostEqual(late["late_fut_delta"], 2.0)
        self.assertAlmostEqual(late["late_basis_close"], 3.0)
        self.assertAlmostEqual(late["late_basis_delta"], 1.0)

    def test_init_analytics_tables_creates_eod_composite_indexes_and_bounds_fallback(self):
        seen_sql = []

        def fake_sql(url, tok, sql, args=None):
            seen_sql.append((sql.strip(), args))
            if "PRAGMA table_info" in sql:
                return (["cid", "name"], [(0, "trade_date"), (1, "fingerprint")])
            if "FROM eod_investor_types" in sql:
                return (["trade_date", "foreign_net"], [("2026-11-20", 100), ("2026-11-19", -50)])
            if "WHERE series = ?" in sql:
                return (["trade_date", "settlement_price"], [("2026-11-20", 920.0)])
            if "FROM eod_futures_series" in sql:
                return (["trade_date", "settlement_price", "oi"], [("2026-11-19", 918.0, 50000)])
            return ([], [])

        with patch.object(pmr, "execute_turso_sql", side_effect=fake_sql):
            pmr.init_analytics_tables("http://x", "t")
            res = pmr.analyze_foreign_footprint("http://x", "t", "2026-11-20", "S50Z26", 920.0, lookback_days=60)

        self.assertTrue(any("idx_eod_futures_series_ser_date" in q for q, _ in seen_sql))
        self.assertTrue(any("idx_eod_investor_types_cat_date" in q for q, _ in seen_sql))
        fb_calls = [(q, a) for q, a in seen_sql if "ORDER BY trade_date DESC, oi DESC" in q]
        self.assertEqual(len(fb_calls), 1)
        self.assertIn("trade_date >= ? AND trade_date <= ?", fb_calls[0][0])
        self.assertEqual(fb_calls[0][1][0], "2026-11-19")
        self.assertEqual(fb_calls[0][1][1], "2026-11-20")
        self.assertEqual(res["history_days"], 2)


if __name__ == "__main__":
    unittest.main()
