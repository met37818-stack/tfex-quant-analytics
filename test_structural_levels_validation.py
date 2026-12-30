import contextlib
import datetime
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from research import structural_levels_validation as slv


class TestStructuralLevelsAutoValidation(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp(prefix="tfex_auto_val_")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _write_report(self, name: str, payload: dict) -> str:
        path = os.path.join(self.tmp_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        return path

    def test_already_validated_series_is_skipped_with_zero_db_queries(self):
        # S50Z26 expired 2026-12-29; report already exists -> ref_date 2026-12-30 must return None
        self._write_report("S50Z26_validation.json", {"series": "S50Z26", "source": "turso", "results": {"n_sessions": 26}})
        due = slv.detect_expired_unvalidated_series(
            ref_date=datetime.date(2026, 12, 30),
            reports_dir=self.tmp_dir,
        )
        self.assertIsNone(due)

        buf = io.StringIO()
        with (
            patch.object(slv, "_make_turso_runner", side_effect=AssertionError("Must not query Turso")),
            patch.object(slv, "load_from_db", side_effect=AssertionError("Must not query DB")),
            contextlib.redirect_stdout(buf),
        ):
            rc = slv.main(["--detect-expired", "--ref-date", "2026-12-30", "--reports-dir", self.tmp_dir])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "")

    def test_active_series_before_expiry_is_skipped(self):
        # S50Z26 validated; S50H27 expires 2027-03-30 -> ref_date 2027-03-29 must return None
        self._write_report("S50Z26_validation.json", {"series": "S50Z26", "source": "turso", "results": {"n_sessions": 26}})
        due = slv.detect_expired_unvalidated_series(
            ref_date=datetime.date(2027, 3, 29),
            reports_dir=self.tmp_dir,
            max_age_days=45,
        )
        self.assertIsNone(due)
        # On expiry day itself (not yet past expiry), still skipped
        due_same_day = slv.detect_expired_unvalidated_series(
            ref_date=datetime.date(2027, 3, 30),
            reports_dir=self.tmp_dir,
            max_age_days=45,
        )
        self.assertIsNone(due_same_day)

    def test_expired_unvalidated_series_is_detected(self):
        # Day after S50H27 expiry (2027-03-31) with no S50H27_validation.json -> detects S50H27
        due = slv.detect_expired_unvalidated_series(
            ref_date=datetime.date(2027, 3, 31),
            reports_dir=self.tmp_dir,
            max_age_days=45,
        )
        self.assertEqual(due, "S50H27")

        buf = io.StringIO()
        with (
            patch.object(slv, "_make_turso_runner", side_effect=AssertionError("Must not query Turso")),
            contextlib.redirect_stdout(buf),
        ):
            rc = slv.main(["--detect-expired", "--ref-date", "2027-03-31", "--reports-dir", self.tmp_dir])
        self.assertEqual(rc, 0)
        self.assertEqual(buf.getvalue().strip(), "S50H27")

    def test_fixture_and_empty_reports_are_never_committable(self):
        fix_path = self._write_report(
            "S50H27_fixture.json",
            {"series": "S50H27", "source": "fixture", "results": {"n_sessions": 48}, "warnings": []},
        )
        warn_fix_path = self._write_report(
            "S50H27_warn_fix.json",
            {
                "series": "S50H27",
                "source": "turso",
                "results": {"n_sessions": 48},
                "warnings": ["Running on synthetic deterministic fixture (--fixture)"],
            },
        )
        empty_path = self._write_report(
            "S50H27_empty.json",
            {"series": "S50H27", "source": "turso", "results": {"n_sessions": 0}, "warnings": []},
        )
        live_path = self._write_report(
            "S50H27_live.json",
            {"series": "S50H27", "source": "turso", "results": {"n_sessions": 52}, "warnings": []},
        )

        self.assertFalse(slv.is_committable_report(fix_path))
        self.assertFalse(slv.is_committable_report(warn_fix_path))
        self.assertFalse(slv.is_committable_report(empty_path))
        self.assertTrue(slv.is_committable_report(live_path))

        self.assertEqual(slv.main(["--verify-committable", fix_path]), 1)
        self.assertEqual(slv.main(["--verify-committable", empty_path]), 1)
        self.assertEqual(slv.main(["--verify-committable", live_path]), 0)

        # Fallback without Turso creds must tag source='fixture' and fail verify-committable
        fallback_out = os.path.join(self.tmp_dir, "S50H27_fallback.json")
        with patch.dict(os.environ, {}, clear=True):
            rc = slv.main(["--series", "S50H27", "--output", fallback_out])
        self.assertEqual(rc, 0)
        self.assertFalse(slv.is_committable_report(fallback_out))

    def test_front_month_window_filtering_and_metadata(self):
        out_path = os.path.join(self.tmp_dir, "S50Z26_fm.json")
        rc = slv.main(["--fixture", "--series", "S50Z26", "--output", out_path])
        self.assertEqual(rc, 0)
        with open(out_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        self.assertEqual(payload["series"], "S50Z26")
        self.assertEqual(payload["window_mode"], "front_month")
        self.assertGreater(payload["total_db_sessions"], payload["front_month_sessions"])
        self.assertGreater(payload["front_month_sessions"], 0)
        self.assertEqual(
            payload["total_db_sessions"],
            payload["front_month_sessions"] + payload["excluded_other_series_sessions"],
        )
        res = payload["results"]
        self.assertEqual(res["window_mode"], "front_month")
        self.assertEqual(res["n_sessions"], payload["front_month_sessions"])
        self.assertEqual(res["front_month_sessions"], payload["front_month_sessions"])
        self.assertEqual(res["total_db_sessions"], payload["total_db_sessions"])
        self.assertEqual(res["rollover_sessions"], res["rollover_split"]["rollover"])
        # All included sessions strictly follow S50U26 expiry (2026-09-29)
        self.assertGreater(res["date_range"][0], "2026-09-29")
        self.assertLessEqual(res["date_range"][1], "2026-12-29")

        # Verify no cross-series shift(-1) leakage on final session of filtered window
        log_df, fut_df, _ = slv.build_synthetic_fixture()
        panel = slv.assemble_panel(log_df, fut_df)
        u26_panel, u26_meta = slv.filter_front_month_window(panel, target_series="S50U26")
        self.assertEqual(u26_meta["window_mode"], "front_month")
        self.assertTrue(u26_panel["next_close"].isna().iloc[-1])
        self.assertTrue(u26_panel["next_high"].isna().iloc[-1])


if __name__ == "__main__":
    unittest.main()
