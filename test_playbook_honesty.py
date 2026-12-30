"""
Regression tests for the 2026-11-23 audit of the daily Telegram playbook.

The numbers in that message were all real, but three classes of output misled the
reader: labels derived from noise, a plan that contradicted the gamma regime it had
just printed, and values printed as 0.0 when the data was simply absent. These tests
pin the behaviour that replaced them.
"""
import datetime
import math
import unittest

import pre_market_radar as pmr


def _playbook(**overrides):
    """Baseline = the real 2026-11-20 snapshot, as verified against TFEX."""
    F = 991.1
    iv = 0.14645
    em = F * iv / math.sqrt(252.0)
    regime, emoji, _ = pmr.decompose_smart_money(5428, -6, 506838)
    kw = dict(
        trade_date="2026-11-20", as_of_time_bkk="06:46",
        futures_ref=F, front_series="S50Z26", atm_iv=iv,
        expected_move_1d=em, upper_1sd=F + em, lower_1sd=F - em,
        tactical_levels={"res_1": 1000, "res_1_oi": 983, "res_2": 1010, "res_2_oi": 1085,
                         "sup_1": 980, "sup_1_oi": 1602, "sup_2": 970, "sup_2_oi": 1479},
        max_pain=1020, call_wall=1100, put_wall=960,
        gamma_flip_val=1016.3, is_positive_gamma=False,
        gamma_zone_title="", gamma_desc="", total_net_gex=-120.5,
        foreign_net=5428, delta_oi=-6, inst_net=753, local_net=-6181,
        flow_regime=regime, flow_emoji=emoji,
        foreign_footprint={"cum_foreign_net": -91273, "cost_basis": 1030.1,
                           "pnl_status": "", "z_desc": "", "divergence_text": "",
                           "history_days": 60},
        options_footprint={"foreign_call_net": -305, "foreign_put_net": 25,
                           "top_call_strike": 1030, "top_call_doi": 257, "top_call_div": 1.17,
                           "call_intent": "Aggressive Call Buying", "top_put_strike": 950,
                           "top_put_doi": 350, "top_put_div": 0.53,
                           "put_intent": "Put Accumulation", "div_threshold": 0.60},
        intraday_rv={"bar_count": 0, "rv_annualized": None, "vol_regime_desc": ""},
        volume_profile={"poc": 995, "vah": 1003, "val": 994, "valid_days": 1,
                        "warmup_days": 1, "confluence_text": ""},
        late_session={"late_fut_delta": None, "late_basis_close": None,
                      "late_basis_delta": None, "has_data": False, "late_session_desc": ""},
        greeks_edge={"records_count": 390, "skew_25d": 2.60, "p_iv_pct": 16.6, "c_iv_pct": 14.0,
                     "skew_desc": "", "daily_breakeven_move": 7.6, "theta_gamma_ratio": 28.9,
                     "dealer_vanna": -129, "dealer_charm": 21},
        total_oi=506838,
    )
    kw.update(overrides)
    return pmr.generate_thai_trading_playbook(**kw)


class TestFlowRegimeNeedsMagnitude(unittest.TestCase):
    def test_oi_change_of_six_contracts_is_not_a_regime(self):
        regime, emoji, desc = pmr.decompose_smart_money(5428, -6, 506838)
        self.assertEqual(regime, "Neutral / Rebalancing")
        self.assertEqual(emoji, "⚪")
        self.assertIn("0.001%", desc)
        self.assertIn("noise", desc)

    def test_a_real_oi_move_still_classifies(self):
        # 6,000 contracts out of 506,838 = 1.18% -> above the 0.5% floor
        regime, _, _ = pmr.decompose_smart_money(5428, -6000, 506838)
        self.assertEqual(regime, "Short Covering")

    def test_without_total_oi_the_legacy_behaviour_is_kept(self):
        regime, _, _ = pmr.decompose_smart_money(5428, -6000)
        self.assertEqual(regime, "Short Covering")

    def test_exactly_at_the_floor_is_still_neutral(self):
        # 0.5% of 100_000 = 500; the comparison is strict <
        regime, _, _ = pmr.decompose_smart_money(1000, 499, 100_000)
        self.assertEqual(regime, "Neutral / Rebalancing")


class TestPlanRespectsGammaRegime(unittest.TestCase):
    def test_negative_gamma_does_not_print_a_mean_reversion_plan(self):
        msg = _playbook()
        self.assertIn("โหมด: ตามเทรนด์", msg)
        self.assertNotIn("แกว่งในกรอบ", msg)

    def test_entries_are_labelled_as_half_size_fades(self):
        msg = _playbook()
        self.assertIn("ครึ่งไม้", msg)
        self.assertIn("🟢 Long", msg)
        self.assertIn("🔴 Short", msg)

    def test_mode_line_shows_gamma_flip_level(self):
        msg = _playbook()
        mode_line = [ln for ln in msg.splitlines() if "โหมด:" in ln][0]
        self.assertIn("1016.3", mode_line)

    def test_positive_gamma_keeps_the_range_plan(self):
        msg = _playbook(gamma_flip_val=950.0, is_positive_gamma=True)
        self.assertIn("โหมด: แกว่งในกรอบ (ยืน &gt;950.0)", msg)
        self.assertIn("ปิด &lt;950.0", msg)


class TestUnknownGammaIsItsOwnState(unittest.TestCase):
    def test_missing_flip_is_reported_not_guessed(self):
        msg = _playbook(gamma_flip_val=float("nan"), is_positive_gamma=None)
        self.assertIn("โหมด: ยังไม่ทราบโซน (n/a)", msg)
        self.assertIn("GFlip n/a", msg)

    def test_no_flip_means_the_watchlist_cannot_use_a_flip_level(self):
        msg = _playbook(gamma_flip_val=float("nan"), is_positive_gamma=None)
        self.assertIn("ยังไม่ทราบ GFlip", msg)


class TestThinDataIsNotPrinted(unittest.TestCase):
    def test_one_day_volume_profile_is_not_published(self):
        msg = _playbook(volume_profile={"poc": 995, "vah": 1003, "val": 994, "valid_days": 1, "warmup_days": 4})
        self.assertNotIn("POC 995", msg)
        self.assertIn("VP (1/5 วันครบแท่ง, แท่งบาง 4 วัน): n/a", msg)

    def test_zero_valid_days_with_twenty_thin_days_is_explained_clearly(self):
        msg = _playbook(volume_profile={"poc": 995, "vah": 1003, "val": 994, "valid_days": 0, "warmup_days": 20})
        self.assertNotIn("0/20 วัน", msg)
        self.assertIn("VP (0/5 วันครบแท่ง, แท่งบาง 20 วัน): n/a", msg)

    def test_missing_late_session_does_not_print_zeros(self):
        msg = _playbook()
        self.assertNotIn("+0.0 จุด", msg)
        self.assertIn("ท้ายตลาด n/a", msg)

    def test_missing_rv_is_shown_as_na(self):
        msg = _playbook()
        self.assertIn("(RV n/a)", msg)

    def test_a_healthy_profile_is_published(self):
        msg = _playbook(volume_profile={"poc": 995, "vah": 1003, "val": 994, "valid_days": 12,
                                        "warmup_days": 12, "confluence_text": "POC ตรง Max Pain"})
        self.assertIn("VP (12d): POC 995 (994–1003)", msg)


class TestPlanIsFalsifiable(unittest.TestCase):
    def test_every_target_carries_a_risk_reward(self):
        msg = _playbook()
        long_line = [ln for ln in msg.splitlines() if "🟢 Long" in ln][0]
        short_line = [ln for ln in msg.splitlines() if "🔴 Short" in ln][0]
        self.assertIn("RR 1:", long_line)
        self.assertIn("RR 1:", short_line)
        self.assertNotIn("RR n/a", msg)

    def test_there_are_separate_do_not_trade_and_stop_fade_lines(self):
        msg = _playbook()
        no_trade_lines = [ln for ln in msg.splitlines() if "⛔ งดเทรด ถ้า:" in ln]
        stop_fade_lines = [ln for ln in msg.splitlines() if "🛑 เลิกสวน ถ้า:" in ln]
        self.assertEqual(len(no_trade_lines), 1)
        self.assertEqual(len(stop_fade_lines), 1)

    def test_message_stays_under_the_telegram_limit(self):
        self.assertLess(len(_playbook()), 4096)


class TestCompactLayout(unittest.TestCase):
    """Compact mobile-friendly dual-series layout with short dash dividers."""

    def test_message_stays_compact_and_uses_short_divider(self):
        msg = _playbook()
        self.assertLessEqual(len(msg), 1200)
        self.assertNotIn("━━━", msg)
        self.assertIn("------------------------", msg)

    def test_greeks_and_footprint_live_in_the_dashboard_not_telegram(self):
        msg = _playbook()
        for token in ("25Δ Skew", "Vanna", "Charm", "Breakeven", "ΔOI", "ทุนต่างชาติ"):
            self.assertNotIn(token, msg, f"{token} is dashboard detail, not a Telegram line")

    def test_dashboard_link_uses_compact_label(self):
        msg = _playbook()
        self.assertIn(">ดูกราฟ Dashboard</a>", msg)


class TestTelegramAuditFixes(unittest.TestCase):
    def test_oi_uses_prev_oi_denominator_and_all_series_label(self):
        regime, emoji, _ = pmr.decompose_smart_money(5000, 30493, 608366)
        msg = _playbook(
            delta_oi=30493,
            total_oi=638859,
            total_oi_prev=608366,
            flow_regime=regime,
            flow_emoji=emoji,
        )
        self.assertIn("OI 638,859 (+5.01%)", msg)
        self.assertNotIn("4.77%", msg)

    def test_oi_falls_back_to_current_oi_when_prev_unavailable(self):
        regime, emoji, _ = pmr.decompose_smart_money(5000, 30493, 638859)
        msg = _playbook(
            delta_oi=30493,
            total_oi=638859,
            total_oi_prev=None,
            flow_regime=regime,
            flow_emoji=emoji,
        )
        self.assertIn("OI 638,859 (+4.77%)", msg)

    def test_low_rr_leg_is_flagged_with_warning(self):
        msg = _playbook(
            futures_ref=1000.6,
            expected_move_1d=7.0,
            upper_1sd=1007.6,
            lower_1sd=993.6,
            tactical_levels={"res_1": 1010, "res_1_oi": 1000, "res_2": 1020, "res_2_oi": 1000,
                             "sup_1": 1000, "sup_1_oi": 1000, "sup_2": 980, "sup_2_oi": 1000},
            max_pain=1010,
            foreign_footprint={"cost_basis": 1005.0},
        )
        long_line = [ln for ln in msg.splitlines() if "🟢 Long" in ln][0]
        short_line = [ln for ln in msg.splitlines() if "🔴 Short" in ln][0]
        self.assertIn("RR 1:0.5", long_line)
        self.assertIn("⚠️ ไม่คุ้มเสี่ยง", long_line)
        self.assertNotIn("⚠️ ไม่คุ้มเสี่ยง", short_line)

    def test_no_trade_condition_includes_half_sd_numeric_value(self):
        msg = _playbook(
            futures_ref=1000.6,
            expected_move_1d=7.0,
            upper_1sd=1007.6,
            lower_1sd=993.6,
            tactical_levels={"res_1": 1010, "res_1_oi": 1000, "res_2": 1020, "res_2_oi": 1000,
                             "sup_1": 1000, "sup_1_oi": 1000, "sup_2": 980, "sup_2_oi": 1000},
        )
        no_trade_line = [ln for ln in msg.splitlines() if "⛔ งดเทรด ถ้า:" in ln][0]
        self.assertIn("1000–1010", no_trade_line)
        self.assertIn("3.5 จุด", no_trade_line)

    def test_unconfirmed_neutral_oi_is_noted_on_stop_fade_line(self):
        msg = _playbook()
        stop_fade_line = [ln for ln in msg.splitlines() if "🛑 เลิกสวน ถ้า:" in ln][0]
        self.assertIn("0.001%", stop_fade_line)

    def test_next_series_info_renders_spread_oi_share_and_dte_expiry(self):
        msg = _playbook(
            trade_date="2026-12-28",
            front_series="S50Z26",
            front_dte=1,
            front_expiry="29 ธ.ค.",
            next_series_info={
                "series": "S50H27",
                "settlement": 996.0,
                "spread": -4.6,
                "oi": 76000,
                "oi_pct": 12.0,
                "dte": 92,
                "expiry": "30 มี.ค.",
            },
        )
        self.assertIn("▸ ปัจจุบัน: <b>S50Z26</b> (DTE ~1d · หมดอายุ 29 ธ.ค.)", msg)
        self.assertIn("▸ ถัดไป: <b>S50H27</b> (DTE ~92d · หมดอายุ 30 มี.ค.)", msg)
        self.assertIn("สเปรด -4.6 (12% OI) · เช็ก rollover/basis ก่อนเทียบราคา", msg)


class TestRadarFormatAndBugFixes(unittest.TestCase):
    def test_sort_quarterly_series_by_expiry_never_by_oi(self):
        ref = datetime.date(2026, 12, 28)
        # Even if H27 has much higher OI in futures_dict, Z26 expires first!
        ordered = pmr._sort_quarterly_series_by_expiry(["S50H27", "S50M27", "S50Z26"], ref)
        self.assertEqual(ordered, ["S50Z26", "S50H27", "S50M27"])

    def test_sort_quarterly_series_filters_expired_when_active_exist(self):
        ref = datetime.date(2026, 12, 31)
        ordered = pmr._sort_quarterly_series_by_expiry(["S50Z26", "S50M27", "S50H27"], ref)
        self.assertEqual(ordered, ["S50H27", "S50M27"])

    def test_short_rr_calculation_and_direction_guard(self):
        # entry 999.4, SL 1003.0, TP 980.0, friction 0.50:
        # net_reward = 19.4 - 0.5 = 18.9; net_risk = 3.6 + 0.5 = 4.1; 18.9 / 4.1 = 4.61 -> 1:4.6
        self.assertEqual(pmr._net_rr(target=980.0, entry=999.4, stop=1003.0, side="short"), "1:4.6")
        # Inverted direction must return n/a
        self.assertEqual(pmr._net_rr(target=980.0, entry=999.4, stop=1003.0, side="long"), "n/a")
        self.assertEqual(pmr._net_rr(target=1010.0, entry=999.4, stop=990.0, side="short"), "n/a")
        self.assertEqual(pmr._net_rr(target=1010.0, entry=999.4, stop=990.0, side="long"), "1:1.0")

    def test_options_wall_dedup_when_equal(self):
        self.assertEqual(pmr._format_opt_wall_summary(1000, 1000, 1000), "C/P wall 1000 · MP 1000")
        self.assertEqual(pmr._format_opt_wall_summary(1100, 960, 1020), "C 1100 / P 960 · MP 1020")
        msg = _playbook(call_wall=1000, put_wall=1000, max_pain=1000)
        self.assertIn("Opt C/P wall 1000 · MP 1000", msg)
        self.assertNotIn("ต้านออปชัน 1000", msg)
        self.assertNotIn("รับออปชัน 1000", msg)

    def test_dual_series_missing_next_metrics_render_na_and_never_copy_current(self):
        msg = _playbook(
            trade_date="2026-12-28",
            front_series="S50Z26",
            front_dte=1,
            front_expiry="29 ธ.ค.",
            next_series_info={
                "series": "S50H27",
                "settlement": 991.5,
                "spread": -7.2,
                "oi": 415192,
                "oi_pct": 67.3,
                "dte": 92,
                "expiry": "30 มี.ค.",
            },
        )
        parts = msg.split("------------------------")
        # Current block, next block, flow/rollover footer, dashboard link (no leading divider)
        self.assertFalse(msg.startswith("------------------------"))
        self.assertEqual(len(parts), 4)
        current_block, next_block, footer_block = parts[0], parts[1], parts[2]
        self.assertIn("📌 <b>S50Z26</b>", current_block)
        self.assertIn("📌 <b>S50H27</b> 991.5", next_block)
        self.assertIn("กรอบ n/a · โหมด: ยังไม่ทราบโซน (n/a)", next_block)
        self.assertIn("🟢 Long   n/a | SL n/a | TP n/a | RR n/a", next_block)
        self.assertIn("🔴 Short  n/a | SL n/a | TP n/a | RR n/a", next_block)
        self.assertIn("⛔ งดเทรด ถ้า: n/a", next_block)
        self.assertIn("🛑 เลิกสวน ถ้า: n/a | ยังไม่ทราบ GFlip", next_block)
        self.assertIn("รับ/ต้าน n/a / n/a · GFlip n/a · Opt n/a · IV n/a (RV n/a)", next_block)
        self.assertIn("VP n/a · ท้ายตลาด n/a", next_block)
        self.assertIn("สเปรด -7.2 (67% OI)", footer_block)
        # Must never leak current series numbers into next block
        self.assertNotIn("GFlip 1016.3", next_block)
        self.assertNotIn("IV 14.6%", next_block)
        self.assertNotIn("Opt C 1100", next_block)

    def test_dual_series_with_real_next_metrics_renders_independent_blocks(self):
        msg = _playbook(
            trade_date="2026-12-28",
            front_series="S50Z26",
            front_dte=1,
            front_expiry="29 ธ.ค.",
            next_series_info={
                "series": "S50H27",
                "settlement": 991.5,
                "spread": -7.2,
                "oi": 415192,
                "oi_pct": 67.3,
                "dte": 92,
                "expiry": "30 มี.ค.",
                "atm_iv": 0.125,
                "expected_move_1d": 7.8,
                "upper_1sd": 999.3,
                "lower_1sd": 983.7,
                "call_wall": 1050.0,
                "put_wall": 925.0,
                "max_pain": 975.0,
                "gamma_flip_val": 985.0,
                "is_positive_gamma": True,
                "tactical_levels": {"sup_1": 975, "sup_2": 950, "res_1": 1000, "res_2": 1025},
            },
        )
        parts = msg.split("------------------------")
        self.assertFalse(msg.startswith("------------------------"))
        self.assertEqual(len(parts), 4)
        next_block, footer_block = parts[1], parts[2]
        self.assertIn("กรอบ 983.7–999.3 (±7.8) · โหมด: แกว่งในกรอบ (ยืน &gt;985.0)", next_block)
        self.assertIn("รับ/ต้าน 975,950 / 1000,1025 · GFlip 985.0 · Opt C 1050 / P 925 · MP 975 · IV 12.5% (RV n/a)", next_block)
        self.assertIn("VP n/a · ท้ายตลาด n/a", next_block)
        self.assertIn("สเปรด -7.2 (67% OI) · เช็ก rollover/basis ก่อนเทียบราคา", footer_block)
        self.assertEqual(msg.count("⛔ งดเทรด ถ้า:"), 2)
        self.assertEqual(msg.count("🛑 เลิกสวน ถ้า:"), 2)

    def test_compute_series_options_metrics_handles_empty_df(self):
        import pandas as pd
        self.assertIsNone(pmr._compute_series_options_metrics(pd.DataFrame(), 995.0, 0.25, 0.01))

    def test_step4_telegram_header_guards_expiry_reason_and_level_check(self):
        msg = _playbook(
            trade_date="2026-12-28",
            as_of_time_bkk="06:46",
            front_series="S50Z26",
            futures_ref=998.8,
            front_dte=4,
            front_expiry="29 ธ.ค.",
            foreign_footprint={"cost_basis": 998.0, "history_days": 45},
            next_series_info={
                "series": "S50H27",
                "settlement": 991.6,
                "spread": -7.2,
                "oi_pct": 67.0,
                "dte": 92,
                "expiry": "30 มี.ค.",
            },
        )
        # Clear EOD vs generation timestamp
        self.assertIn("EOD 28 ธ.ค. (สร้าง 06:46)", msg)
        # Spread pair tag + % OI share
        self.assertIn("[H27-Z26] สเปรด -7.2 (67% OI)", msg)
        # Separate meaning tags for no-trade filter vs invalidation
        self.assertIn("(กรองก่อนเข้า)", msg)
        self.assertIn("(ผิดทาง/เปลี่ยนโหมด)", msg)
        # Near-expiry concrete reason on trade legs
        long_line = [ln for ln in msg.splitlines() if "🟢 Long" in ln][0]
        self.assertIn("ใกล้หมดอายุ · ครึ่งไม้", long_line)
        # Exactly 1 meaning-first level check line respecting +/-2.0 deadband
        lc_lines = [ln for ln in msg.splitlines() if "📊 " in ln]
        self.assertEqual(len(lc_lines), 1)
        self.assertIn("n=45d", lc_lines[0])
        self.assertIn("Near Cost/Neutral", lc_lines[0])

    def test_step4_level_check_small_n_and_low_rr_reason(self):
        msg_small = _playbook(
            foreign_footprint={"cost_basis": 995.0, "history_days": 8},
            futures_ref=1000.6,
            expected_move_1d=7.0,
            upper_1sd=1007.6,
            lower_1sd=993.6,
            tactical_levels={"res_1": 1005, "res_1_oi": 1000, "res_2": 1020, "res_2_oi": 1000,
                             "sup_1": 1000, "sup_1_oi": 1000, "sup_2": 980, "sup_2_oi": 1000},
        )
        self.assertIn("รอเก็บเพิ่ม (n=8/20d)", msg_small)
        self.assertIn("RR ต่ำกว่าเกณฑ์ · หักค่าคอมไม่คุ้ม", msg_small)
        self.assertIn("?v=2026-11-20", msg_small)

    def test_telegram_html_rv_oi_sl_rr_consistency(self):
        import os
        import pandas as pd

        vol_ts = [
            {"trade_date": "2026-12-28", "atm_iv": 0.118, "rv_annualized": 0.099, "bar_count": 355},
            {"trade_date": "2026-12-29", "atm_iv": 0.117, "rv_annualized": 0.028, "bar_count": 120},
        ]
        # RR math check (worst-case Long entry = 1001.0, SL = 990.0, TP = 1020 / 1025, friction = 0.5)
        self.assertEqual(pmr._net_rr(1020.0, 1001.0, 990.0, side="long"), "1:1.6")
        self.assertEqual(pmr._net_rr(1025.0, 1001.0, 990.0, side="long"), "1:2.0")

        msg = _playbook(
            trade_date="2026-12-29",
            front_series="S50H27",
            futures_ref=1008.4,
            atm_iv=0.117,
            expected_move_1d=7.4,
            upper_1sd=1015.8,
            lower_1sd=1001.0,
            gamma_flip_val=978.0,
            is_positive_gamma=True,
            max_pain=1025.0,
            tactical_levels={
                "res_1": 1020, "res_1_oi": 1000, "res_2": 1030, "res_2_oi": 1000,
                "sup_1": 1000, "sup_1_oi": 1000, "sup_2": 990, "sup_2_oi": 1000,
            },
            intraday_rv={"rv_annualized": 0.028, "bar_count": 120},
            vol_time_series=vol_ts,
            volume_profile={"poc": None, "vah": None, "val": None, "valid_days": 0, "warmup_days": 20},
            total_oi=697285,
            total_oi_prev=879300,
            delta_oi=697285 - 879300,
            oi_is_cross_series=True,
            flow_rolled_over=True,
        )
        # Telegram must NEVER emit the unqualified partial-day RV 2.8%
        self.assertNotIn("RV 2.8%", msg)
        self.assertIn("RV 9.9%", msg)
        self.assertIn("วันนี้แท่งบาง 120/310", msg)
        # OI delta labeled as market-wide + flagged for large expiry/rollover swing
        self.assertIn("OI 697,285 (-20.70%) [รวมทุกซีรีส์]", msg)
        self.assertIn("เปลี่ยนแรง/วันเปลี่ยนซีรีส์", msg)
        # Incomplete VP flagged explicitly
        self.assertIn("⚠️ VP (0/5 วันครบแท่ง, แท่งบาง 20 วัน): n/a", msg)
        # SL <990 vs regime flip <978.0 clearly distinguished + widened entry zone & recomputed RR
        self.assertIn("1000.0–1002.6", msg)
        self.assertNotIn("1000.0–1001.0", msg)
        self.assertIn("SL &lt;990", msg)
        self.assertIn("ปิด &lt;978.0 (SL ไม้ ≠ เปลี่ยนโหมดตลาด)", msg)
        self.assertEqual(pmr._net_rr(1020.0, 1002.6, 990.0, side="long"), "1:1.3")
        self.assertEqual(pmr._net_rr(1025.0, 1002.6, 990.0, side="long"), "1:1.7")
        self.assertIn("RR 1:1.3 / 1:1.7", msg)

        # No qualified RV at all -> never print 2.8%, flag partial bar count explicitly
        msg_no_qual = _playbook(
            intraday_rv={"rv_annualized": 0.028, "bar_count": 120},
            vol_time_series=[{"trade_date": "2026-12-29", "atm_iv": 0.117, "rv_annualized": 0.028, "bar_count": 120}],
        )
        self.assertNotIn("RV 2.8%", msg_no_qual)
        self.assertIn("RV n/a · แท่งบาง 120/310", msg_no_qual)

        # HTML Executive Summary agrees on qualified RV 9.9%, entry zone 1000.0–1002.6, and RR 1:1.3 / 1:1.7
        res_df = pd.DataFrame([
            {"strike": 990.0, "call_oi": 100, "put_oi": 500, "iv": 0.12, "gamma": 0.002,
             "call_gex_mb": 0.2, "put_gex_mb": -0.5, "net_gex_mb": -0.3, "cum_gex": -0.3},
            {"strike": 1020.0, "call_oi": 600, "put_oi": 100, "iv": 0.11, "gamma": 0.002,
             "call_gex_mb": 0.8, "put_gex_mb": -0.2, "net_gex_mb": 0.6, "cum_gex": 0.3},
        ])
        html_path = pmr.build_interactive_dashboard(
            trade_date="2026-12-29",
            futures_ref=1008.4,
            front_series="S50H27",
            next_series="S50H27",
            res_df=res_df,
            gamma_flip_cum=978.0,
            call_wall=1020.0,
            put_wall=990.0,
            max_pain=1025.0,
            iv_df_front=pd.DataFrame([{"strike": 1000.0, "option_type": "C", "iv": 0.117, "oi": 200}]),
            iv_df_next=pd.DataFrame(),
            foreign_regime="Short Covering",
            upper_1sd=1015.8,
            lower_1sd=1001.0,
            tactical_levels={"sup_2": 990.0, "sup_1": 1000.0, "res_1": 1020.0, "res_2": 1030.0},
            vol_time_series=vol_ts,
            write_public_index=False,
        )
        try:
            with open(html_path, "r", encoding="utf-8") as f:
                html_out = f.read()
            self.assertIn("IV <code>11.7%</code>", html_out)
            self.assertIn("vs แกว่งจริง 9.9% (1/2d)", html_out)
            self.assertIn("1000.0–1002.6", html_out)
            self.assertNotIn("1000.0–1001.0", html_out)
            self.assertIn("1:1.3 / 1:1.7", html_out)
            self.assertNotIn("1:1.6", html_out)
        finally:
            if os.path.exists(html_path):
                os.remove(html_path)

    def test_min_entry_zone_width_and_rr_recompute(self):
        # S50H27 narrow Long zone (1.0 pt -> 2.6 pts at 1-SD 7.4)
        self.assertEqual(pmr._compute_entry_zone(1001.0, 1000.0, "long", 7.4), (1000.0, 1002.6))
        # Narrow Short zone expands downward from upper anchor
        self.assertEqual(pmr._compute_entry_zone(1020.0, 1020.5, "short", 7.4), (1017.9, 1020.5))
        # Already-wide zone stays untouched
        self.assertEqual(pmr._compute_entry_zone(993.6, 1000.0, "long", 7.0), (993.6, 1000.0))
        # Low-vol floor (2.0 pts) and high-vol cap (5.0 pts)
        self.assertEqual(pmr._compute_entry_zone(1000.0, 1000.0, "long", 3.0), (1000.0, 1002.0))
        self.assertEqual(pmr._compute_entry_zone(1000.0, 1000.0, "long", None), (1000.0, 1002.0))
        self.assertEqual(pmr._compute_entry_zone(1000.0, 1001.0, "long", 25.0), (1000.0, 1005.0))


if __name__ == "__main__":
    unittest.main()
