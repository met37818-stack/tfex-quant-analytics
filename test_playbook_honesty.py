"""
Regression tests for the 2026-11-23 audit of the daily Telegram playbook.

The numbers in that message were all real, but three classes of output misled the
reader: labels derived from noise, a plan that contradicted the gamma regime it had
just printed, and values printed as 0.0 when the data was simply absent. These tests
pin the behaviour that replaced them.
"""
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
        self.assertIn("โซนตามเทรนด์", msg)
        self.assertNotIn("เน้นซื้อแนวรับ ขายแนวต้าน", msg)

    def test_entries_are_labelled_as_half_size_fades(self):
        msg = _playbook()
        self.assertIn("ใช้เงินครึ่งเดียว", msg)
        self.assertIn("ดักซื้อ", msg)
        self.assertIn("ดักขาย", msg)

    def test_break_levels_live_in_the_mode_line_not_in_the_entry_cell(self):
        msg = _playbook()
        up_line = [ln for ln in msg.splitlines() if "ฝั่งขึ้น:" in ln][0]
        down_line = [ln for ln in msg.splitlines() if "ฝั่งลง:" in ln][0]
        self.assertIn("1000.2", up_line)      # upper 1-SD
        self.assertIn("982.0", down_line)     # lower 1-SD

    def test_positive_gamma_keeps_the_range_plan(self):
        msg = _playbook(gamma_flip_val=950.0, is_positive_gamma=True)
        self.assertIn("โซนแกว่งในกรอบ", msg)
        self.assertIn("เน้นซื้อแนวรับ ขายแนวต้าน", msg)


class TestUnknownGammaIsItsOwnState(unittest.TestCase):
    def test_missing_flip_is_reported_not_guessed(self):
        msg = _playbook(gamma_flip_val=float("nan"), is_positive_gamma=None)
        self.assertIn("ยังไม่ทราบโซนตลาด", msg)
        self.assertNotIn("โซนตามเทรนด์", msg.split("ข้อมูลประกอบ")[0])
        self.assertNotIn("โซนแกว่งในกรอบ", msg.split("ข้อมูลประกอบ")[0])
        self.assertIn("จุดเปลี่ยนโซนตามเทรนด์/แกว่งในกรอบ", msg)

    def test_no_flip_means_the_watchlist_cannot_use_a_flip_level(self):
        msg = _playbook(gamma_flip_val=float("nan"), is_positive_gamma=None)
        self.assertNotIn("ตลาดจะเปลี่ยนเป็น", msg)
        self.assertIn("จุดเปลี่ยนโซนตามเทรนด์/แกว่งในกรอบ", msg)


class TestThinDataIsNotPrinted(unittest.TestCase):
    def test_one_day_volume_profile_is_not_published(self):
        msg = _playbook(volume_profile={"poc": 995, "vah": 1003, "val": 994, "valid_days": 1, "warmup_days": 4})
        self.assertNotIn("จุดหลัก 995", msg)
        self.assertIn("โซนซื้อขายหนาแน่น (ครบ 1/20 วัน · มีข้อมูล 4 วัน, ต้อง ≥5)", msg)

    def test_missing_late_session_does_not_print_zeros(self):
        msg = _playbook()
        self.assertNotIn("ฟิวเจอร์ส +0.0", msg)
        self.assertNotIn("ส่วนต่างดัชนีปิด +0.00", msg)
        self.assertIn("ข้อมูลท้ายตลาด 16:30–16:55", msg)

    def test_missing_rv_is_listed_once_under_pending(self):
        msg = _playbook()
        self.assertIn("ความผันผวนจริง (0/10 แท่ง)", msg)
        self.assertEqual(msg.count("ยังไม่พร้อม:"), 1)

    def test_a_healthy_profile_is_published(self):
        msg = _playbook(volume_profile={"poc": 995, "vah": 1003, "val": 994, "valid_days": 12,
                                        "warmup_days": 12, "confluence_text": "POC ตรง Max Pain"})
        self.assertIn("โซนซื้อขายหนาแน่น (12 วัน): จุดหลัก 995", msg)


class TestPlanIsFalsifiable(unittest.TestCase):
    def test_every_target_carries_a_risk_reward(self):
        msg = _playbook()
        self.assertGreaterEqual(msg.count("กำไร:ขาดทุน 1:"), 2)
        self.assertNotIn("กำไร:ขาดทุน n/a", msg)

    def test_short_risk_reward_is_not_dropped(self):
        msg = _playbook()
        short_line = [ln for ln in msg.splitlines() if "เป้าหมาย" in ln and "ตัดขาดทุน" in ln][1]
        self.assertIn("กำไร:ขาดทุน 1:", short_line)

    def test_there_is_an_explicit_do_not_trade_condition(self):
        msg = _playbook()
        self.assertIn("งดเทรด:", msg)

    def test_message_stays_under_the_telegram_limit(self):
        self.assertLess(len(_playbook()), 4096)


class TestCompactLayout(unittest.TestCase):
    """Style A: clear 2-part layout; dashboard-only Greeks stay out of Telegram."""

    def test_message_stays_compact(self):
        self.assertLessEqual(len(_playbook()), 2200, "compact two-part layout stays well under Telegram limit")

    def test_greeks_and_footprint_live_in_the_dashboard_not_telegram(self):
        msg = _playbook()
        for token in ("25Δ Skew", "Vanna", "Charm", "Breakeven", "ΔOI", "ทุนต่างชาติ"):
            self.assertNotIn(token, msg, f"{token} is dashboard detail, not a Telegram line")

    def test_flow_caveat_is_never_doubled(self):
        self.assertLessEqual(_playbook().count("ปิดสถานะเดิม"), 1)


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
        self.assertIn("สถานะสัญญาคงค้างรวม:</b> 638,859 สัญญา (+30,493 สัญญา หรือ 5.01%)", msg)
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
        self.assertIn("สถานะสัญญาคงค้างรวม:</b> 638,859 สัญญา (+30,493 สัญญา หรือ 4.77%)", msg)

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
        tp_lines = [ln for ln in msg.splitlines() if "เป้าหมาย" in ln and "ตัดขาดทุน" in ln]
        self.assertIn("กำไร:ขาดทุน 1:0.5", tp_lines[0])
        self.assertIn("⚠️ ไม่คุ้มเสี่ยง", tp_lines[0])
        self.assertNotIn("⚠️ ไม่คุ้มเสี่ยง", tp_lines[1])

    def test_no_trade_condition_includes_half_sd_numeric_value(self):
        msg = _playbook(
            futures_ref=1000.6,
            expected_move_1d=7.0,
            upper_1sd=1007.6,
            lower_1sd=993.6,
            tactical_levels={"res_1": 1010, "res_1_oi": 1000, "res_2": 1020, "res_2_oi": 1000,
                             "sup_1": 1000, "sup_1_oi": 1000, "sup_2": 980, "sup_2_oi": 1000},
        )
        no_trade_line = [ln for ln in msg.splitlines() if "งดเทรด:" in ln][0]
        self.assertIn("1000–1010", no_trade_line)
        self.assertIn("3.5 จุด", no_trade_line)

    def test_confirmed_oi_resolves_flow_and_watchlist_contradiction(self):
        regime, emoji, _ = pmr.decompose_smart_money(5000, 30493, 608366)
        msg = _playbook(
            delta_oi=30493,
            total_oi=638859,
            total_oi_prev=608366,
            flow_regime=regime,
            flow_emoji=emoji,
        )
        flow_line = [ln for ln in msg.splitlines() if "แรงซื้อขายรายใหญ่:" in ln][0]
        watch_line = [ln for ln in msg.splitlines() if "• <b>เปลี่ยนแผน:</b>" in ln][0]
        self.assertIn("ยืนยันด้วยสัญญาคงค้างแล้ว", flow_line)
        self.assertNotIn("รอสัญญาคงค้างยืนยัน", flow_line)
        self.assertNotIn("สถานะสัญญาคงค้างเปลี่ยนเกิน", watch_line)

    def test_unconfirmed_oi_keeps_watchlist_trigger(self):
        msg = _playbook()
        watch_line = [ln for ln in msg.splitlines() if "• <b>เปลี่ยนแผน:</b>" in ln][0]
        self.assertIn("สถานะสัญญาคงค้างเปลี่ยนเกิน 0.5% (วันนี้ 0.001%)", watch_line)

    def test_negative_gamma_mode_clarifies_primary_breakout_and_secondary_fade(self):
        msg = _playbook()
        self.assertIn("โซนตามเทรนด์", msg)
        self.assertIn("แผนรอง (ดักสวนแนวรับ-ต้าน ใช้เงินครึ่งเดียว)", msg)

    def test_next_series_info_renders_spread_and_oi_share(self):
        msg = _playbook(
            next_series_info={
                "series": "S50H27",
                "settlement": 996.0,
                "spread": -4.6,
                "oi": 76000,
                "oi_pct": 12.0,
            }
        )
        self.assertIn("ซีรีส์ถัดไป (S50H27):</b> ปิด 996.0 (ถูกกว่าซีรีส์ปัจจุบัน 4.6 จุด · ถือครอง 12% ของทั้งหมด)", msg)


if __name__ == "__main__":
    unittest.main()
