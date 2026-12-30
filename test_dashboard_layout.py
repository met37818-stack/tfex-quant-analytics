import math
import os
import re
import unittest
from unittest.mock import patch

import pandas as pd

import pre_market_radar as pmr


class TestDashboardLayout(unittest.TestCase):
    @staticmethod
    def _count_rendered_plotly_plots(html: str) -> int:
        scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.DOTALL)
        return sum(
            len(re.findall(r'Plotly\.newPlot\(\s*"[0-9a-f-]{36}"', script))
            for script in scripts
            if script.lstrip().startswith("window.PLOTLYENV=")
        )

    def setUp(self):
        self.trade_date = "2099-12-31"
        self.res_df = pd.DataFrame([
            {
                "strike": 900.0, "call_oi": 1200, "put_oi": 5400, "iv": 0.14, "gamma": 0.002,
                "call_gex_mb": 1.2, "put_gex_mb": -4.5, "net_gex_mb": -3.3, "cum_gex": -3.3,
            },
            {
                "strike": 920.0, "call_oi": 4100, "put_oi": 3800, "iv": 0.12, "gamma": 0.004,
                "call_gex_mb": 6.8, "put_gex_mb": -2.1, "net_gex_mb": 4.7, "cum_gex": 1.4,
            },
            {
                "strike": 940.0, "call_oi": 6500, "put_oi": 900, "iv": 0.11, "gamma": 0.002,
                "call_gex_mb": 5.1, "put_gex_mb": -0.5, "net_gex_mb": 4.6, "cum_gex": 6.0,
            },
        ])
        self.iv_front = pd.DataFrame([
            {"strike": 900.0, "option_type": "C", "iv": 0.135},
            {"strike": 900.0, "option_type": "P", "iv": 0.155},
            {"strike": 920.0, "option_type": "C", "iv": 0.120},
            {"strike": 920.0, "option_type": "P", "iv": 0.128},
            {"strike": 940.0, "option_type": "C", "iv": 0.112},
            {"strike": 940.0, "option_type": "P", "iv": 0.130},
        ])
        self.iv_next = pd.DataFrame([
            {"strike": 920.0, "option_type": "C", "iv": 0.132},
        ])
        self.foreign_footprint = {
            "cum_foreign_net": 12345,
            "cost_basis": 914.5,
            "z_desc": "Outlier Buy",
            "divergence_text": "Confluent",
            "series_data": [
                {"trade_date": "2099-12-29", "settlement_price": 912.0, "cost_basis": 911.0, "foreign_net": 1500},
                {"trade_date": "2099-12-30", "settlement_price": 916.0, "cost_basis": 913.0, "foreign_net": -400},
                {"trade_date": "2099-12-31", "settlement_price": 921.0, "cost_basis": 914.5, "foreign_net": 2100},
            ],
        }
        self.vol_time_series = [
            {"date": "2099-12-30", "atm_iv": 0.118, "rv_annualized": 0.095},
            {"date": "2099-12-31", "atm_iv": 0.120, "rv_annualized": 0.100},
        ]

    def tearDown(self):
        report_file = f"premarket_report_{self.trade_date}.html"
        if os.path.exists(report_file):
            os.remove(report_file)

    def test_five_independent_charts_and_takeaways_boxes_without_turso(self):
        with patch.object(pmr, "execute_turso_sql", side_effect=AssertionError("Must not query Turso")):
            html_path = pmr.build_interactive_dashboard(
                trade_date=self.trade_date,
                futures_ref=921.0,
                front_series="S50Z99",
                next_series="S50H00",
                res_df=self.res_df,
                gamma_flip_cum=915.0,
                call_wall=940.0,
                put_wall=900.0,
                max_pain=920.0,
                iv_df_front=self.iv_front,
                iv_df_next=self.iv_next,
                foreign_regime="Long Build-up",
                upper_1sd=928.0,
                lower_1sd=914.0,
                foreign_footprint=self.foreign_footprint,
                vol_time_series=self.vol_time_series,
                write_public_index=False,
            )

        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # 5 separate chart cards & 5 separate takeaways boxes
        self.assertEqual(re.findall(r'id="chart-card-(\d+)"', html), ["1", "2", "3", "4", "5"])
        self.assertEqual(re.findall(r'data-chart="(\d+)"', html), ["1", "2", "3", "4", "5"])
        self.assertEqual(self._count_rendered_plotly_plots(html), 5)

        # Grounded data checks in observation boxes
        self.assertIn("921.0", html)
        self.assertIn("914.5", html)
        self.assertIn("+2,100", html)
        self.assertIn("12.00%", html)
        self.assertIn("10.00%", html)
        self.assertIn("Positive Gamma", html)
        self.assertIn("11,800", html)  # total Call OI: 1200 + 4100 + 6500
        self.assertIn("10,100", html)  # total Put OI: 5400 + 3800 + 900

    def test_empty_optional_inputs_render_honest_fallbacks(self):
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=920.0,
            front_series="S50Z99",
            next_series="S50H00",
            res_df=self.res_df,
            gamma_flip_cum=math.nan,
            call_wall=940.0,
            put_wall=900.0,
            max_pain=920.0,
            iv_df_front=pd.DataFrame(),
            iv_df_next=pd.DataFrame(),
            foreign_regime="Neutral",
            foreign_footprint=None,
            vol_time_series=None,
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        self.assertEqual(re.findall(r'data-chart="(\d+)"', html), ["1", "2", "3", "4", "5"])
        self.assertIn("ไม่มีข้อมูลย้อนหลังของ ATM IV และ Daily RV", html)
        self.assertIn("ไม่พบจุดตัด Gamma Flip", html)
        self.assertIn("ไม่มีข้อมูล Strike-level IV", html)

    def test_crowded_vlines_are_staggered_and_non_overlapping(self):
        import plotly.graph_objects as go

        fig = go.Figure()
        strikes = [940.0, 950.0, 960.0, 970.0, 980.0, 990.0, 1000.0]
        vlines = [
            {"x": 960.0, "color": "#FF5252", "text": "Put Wall: 960", "prefer": "bottom"},
            {"x": 972.4, "color": "#B388FF", "text": "Lower 1-SD: 972.4", "prefer": "top"},
            {"x": 975.0, "color": "#FFD600", "text": "Flip: 975.0", "prefer": "bottom"},
            {"x": 980.0, "color": "#00E5FF", "text": "F: 980.0", "prefer": "top"},
            {"x": 987.6, "color": "#B388FF", "text": "Upper 1-SD: 987.6", "prefer": "bottom"},
            {"x": 990.0, "color": "#69F0AE", "text": "Call Wall: 990", "prefer": "top"},
        ]
        top_t, bot_t = pmr._add_non_overlapping_vlines(fig, vlines, strikes)
        self.assertGreaterEqual(top_t, 1)
        self.assertGreaterEqual(bot_t, 1)
        self.assertEqual(len(fig.layout.annotations), 6)

        # Every annotation must sit outside [0, 1] paper y-range and have a pill background
        for ann in fig.layout.annotations:
            self.assertEqual(ann.yref, "paper")
            self.assertTrue(ann.y > 1.0 or ann.y < 0.0, f"Annotation {ann.text} inside plot: y={ann.y}")
            self.assertTrue(bool(ann.bgcolor))
            self.assertTrue(bool(ann.bordercolor))

    def test_colliding_wall_and_max_pain_vlines_merge_cleanly(self):
        import plotly.graph_objects as go

        fig_all = go.Figure()
        strikes = [950.0, 975.0, 1000.0, 1025.0, 1050.0]
        vlines_all = [
            {"x": 1000.0, "color": "#69F0AE", "text": "Call Wall: 1000", "prefer": "top"},
            {"x": 1000.0, "color": "#FF5252", "text": "Put Wall: 1000", "prefer": "bottom"},
            {"x": 1000.0, "color": "#FFD600", "text": "Max Pain: 1000", "prefer": "top"},
        ]
        pmr._add_non_overlapping_vlines(fig_all, vlines_all, strikes)
        self.assertEqual(len(fig_all.layout.annotations), 1)
        self.assertEqual(fig_all.layout.annotations[0].text, "C/P/MP: 1000")
        self.assertEqual(len(fig_all.layout.shapes), 1)

        fig_cp = go.Figure()
        vlines_cp = [
            {"x": 1000.0, "color": "#69F0AE", "text": "Call Wall: 1000", "prefer": "top"},
            {"x": 1000.0, "color": "#FF5252", "text": "Put Wall: 1000", "prefer": "bottom"},
        ]
        pmr._add_non_overlapping_vlines(fig_cp, vlines_cp, strikes)
        self.assertEqual(len(fig_cp.layout.annotations), 1)
        self.assertEqual(fig_cp.layout.annotations[0].text, "C/P Wall: 1000")
        self.assertEqual(len(fig_cp.layout.shapes), 1)

    def test_dual_series_toggle_switches_chart3_chart5_and_meta(self):
        next_res_df = pd.DataFrame([
            {
                "strike": 975.0, "call_oi": 100, "put_oi": 900, "iv": 0.13, "gamma": 0.002,
                "call_gex_mb": 0.2, "put_gex_mb": -1.5, "net_gex_mb": -1.3, "cum_gex": -1.3,
            },
            {
                "strike": 1000.0, "call_oi": 2000, "put_oi": 1800, "iv": 0.125, "gamma": 0.003,
                "call_gex_mb": 3.0, "put_gex_mb": -2.7, "net_gex_mb": 0.3, "cum_gex": -1.0,
            },
        ])
        next_metrics = {
            "res_df": next_res_df,
            "gamma_flip_val": 964.2,
            "call_wall": 1000.0,
            "put_wall": 1000.0,
            "max_pain": 1000.0,
            "upper_1sd": 999.3,
            "lower_1sd": 983.7,
        }
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.7,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=self.res_df,
            gamma_flip_cum=996.1,
            call_wall=1100.0,
            put_wall=950.0,
            max_pain=1010.0,
            iv_df_front=self.iv_front,
            iv_df_next=self.iv_next,
            foreign_regime="Short Covering",
            upper_1sd=1004.8,
            lower_1sd=992.6,
            foreign_footprint=self.foreign_footprint,
            vol_time_series=self.vol_time_series,
            write_public_index=False,
            next_ref=991.5,
            next_series_info={"series": "S50H27", "settlement": 991.5, "spread": -7.2, "oi_pct": 67.3, "dte": 95, "expiry": "30 มี.ค."},
            next_series_metrics=next_metrics,
            front_dte=4,
            front_expiry="29 ธ.ค.",
            generated_at_bkk="06:46",
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # Toggle UI and JS exist (both/front/next + resize handler)
        self.assertIn("switchSeries('both')", html)
        self.assertIn("switchSeries('front')", html)
        self.assertIn("switchSeries('next')", html)
        self.assertIn("function switchSeries(mode)", html)
        self.assertIn("window.addEventListener('resize', resizeVisiblePlots)", html)
        self.assertIn("Plotly.Plots.resize", html)
        # Side-by-side grids for Chart 3 and Chart 5, both visible by default
        self.assertIn('data-series-grid="3"', html)
        self.assertIn('data-series-grid="5"', html)
        self.assertIn("grid-template-columns: repeat(2, minmax(0, 1fr))", html)
        self.assertNotIn('data-series-panel="next" class="series-hidden"', html)
        # Chart 4 stays a single overlaid chart (no side-by-side grid)
        c4_section = html.split('id="chart-card-4"', 1)[1].split('id="chart-card-5"', 1)[0]
        self.assertNotIn("dual-series-grid", c4_section)
        # 7 Plotly plots total (Charts 1, 2, 4 + front/next for Charts 3 & 5)
        self.assertEqual(self._count_rendered_plotly_plots(html), 7)
        # Merged wall label in next_series Chart 3/5 (Plotly JSON escapes '/' as '\u002f')
        html_norm = html.replace(r"\u002f", "/")
        self.assertIn("C/P Wall: 1000", html_norm)
        self.assertIn("C/P/MP: 1000", html_norm)
        self.assertIn("C/P wall 1000 · MP 1000", html)
        self.assertIn("991.5", html)
        self.assertIn("964.2", html)

    def test_rollover_data_quality_and_stale_badges(self):
        stale_date = "2020-01-02"
        stale_file = f"premarket_report_{stale_date}.html"
        try:
            html_path = pmr.build_interactive_dashboard(
                trade_date=stale_date,
                futures_ref=998.7,
                front_series="S50Z26",
                next_series="S50H27",
                res_df=self.res_df,
                gamma_flip_cum=996.1,
                call_wall=1100.0,
                put_wall=950.0,
                max_pain=1010.0,
                iv_df_front=self.iv_front,
                iv_df_next=self.iv_next,
                foreign_regime="Short Covering",
                vol_time_series=[
                    {"date": "2020-01-01", "atm_iv": 0.11, "rv_annualized": None},
                    {"date": "2020-01-02", "atm_iv": 0.12, "rv_annualized": None},
                ],
                volume_profile={"poc": None, "vah": None, "val": None, "valid_days": 0, "warmup_days": 20},
                late_session={"has_data": False, "late_fut_delta": None, "late_basis_close": None, "late_basis_delta": None},
                next_series_info={"series": "S50H27", "settlement": 991.5, "spread": -7.2, "oi_pct": 67.3, "dte": 95, "expiry": "30 มี.ค."},
                front_dte=4,
                front_expiry="29 ธ.ค.",
                generated_at_bkk="06:46",
                write_public_index=False,
            )
            with open(html_path, "r", encoding="utf-8") as f:
                html = f.read()

            self.assertIn("Generated 06:46 ICT", html)
            self.assertIn("⚠️ Stale EOD: 2020-01-02", html)
            self.assertIn("⚠️ Rollover:", html)
            self.assertIn("S50H27 67% OI", html)
            self.assertIn("S50Z26 DTE ~4d (29 ธ.ค.)", html)
            self.assertIn("⚠️ ขาดข้อมูล:", html)
            self.assertIn("RV 0/2", html)
            self.assertIn("VP 0/5 วันครบแท่ง (แท่งบาง 20d)", html)
            self.assertIn("ท้ายตลาด n/a", html)
        finally:
            if os.path.exists(stale_file):
                os.remove(stale_file)

    def test_chart3_gex_scaling_peak_labels_and_shaded_1sd_band(self):
        tiny_res_df = pd.DataFrame([
            {
                "strike": 980.0, "call_oi": 100, "put_oi": 50, "iv": 0.12, "gamma": 0.002,
                "call_gex_mb": 0.0012, "put_gex_mb": -0.0002, "net_gex_mb": 0.0010, "cum_gex": 0.0010,
            },
            {
                "strike": 1000.0, "call_oi": 300, "put_oi": 100, "iv": 0.11, "gamma": 0.003,
                "call_gex_mb": 0.0028, "put_gex_mb": -0.0008, "net_gex_mb": 0.0020, "cum_gex": 0.0030,
            },
        ])
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.7,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=tiny_res_df,
            gamma_flip_cum=996.1,
            call_wall=1000.0,
            put_wall=980.0,
            max_pain=1000.0,
            iv_df_front=self.iv_front,
            iv_df_next=self.iv_next,
            foreign_regime="Short Covering",
            upper_1sd=1004.8,
            lower_1sd=992.6,
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # Dynamic scale prevents +0.00 MB/pt
        self.assertIn("kTHB/pt", html)
        self.assertNotIn("+0.00 MB/pt", html)
        # All bars positive -> must not falsely label a positive bar as ลบสูงสุด
        self.assertNotIn("ลบสูงสุดที่ Strike", html)
        self.assertIn("ต่ำสุดที่ Strike", html)
        # 1-SD rendered as shaded band legend (Plotly JSON escapes en-dash as \u2013)
        self.assertIn("1-SD Band (992.6–1004.8)", html.replace(r"\u2013", "–"))
        self.assertNotIn("Upper 1-SD:", html)
        self.assertNotIn("Lower 1-SD:", html)

    def test_chart4_iv_outlier_clip_skew_sign_and_atm_term_alignment(self):
        iv_front_spike = pd.DataFrame([
            {"strike": 950.0, "option_type": "P", "iv": 0.11},
            {"strike": 1000.0, "option_type": "P", "iv": 0.10},
            {"strike": 1000.0, "option_type": "C", "iv": 0.10},
            {"strike": 1050.0, "option_type": "C", "iv": 0.18},
            {"strike": 1150.0, "option_type": "C", "iv": 0.78},  # OTM blowout spike
        ])
        iv_next_term = pd.DataFrame([
            {"strike": 990.0, "option_type": "C", "iv": 0.125},
            {"strike": 1000.0, "option_type": "C", "iv": 0.145},
        ])
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.7,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=self.res_df,
            gamma_flip_cum=996.1,
            call_wall=1000.0,
            put_wall=1000.0,
            max_pain=1000.0,
            iv_df_front=iv_front_spike,
            iv_df_next=iv_next_term,
            foreign_regime="Neutral",
            next_ref=991.5,
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # Outlier 78% spike clipped and reported explicitly
        self.assertIn("ตัดค่าผิดปกติ (Outlier)", html)
        self.assertIn("<code>1</code> จุด", html)
        # Call IV > Put IV: mean(10%, 18%) - 11% = 3.00%, must print positive (+3.00%) never (-3.00%)
        self.assertIn("Call IV สูงกว่า Put IV (<code>+3.00%</code>)", html)
        self.assertNotIn("(-3.00%)", html)
        # Term structure compares @1000 (front) vs @990 (next_ref=991.5)
        self.assertIn("@1000 <code>10.00%</code> vs @990 <code>12.50%</code>", html)
        # Chart 5 takeaways keep explicit C/P/MP wall facts even when merged
        self.assertIn("แนวโครงสร้าง (C/P/MP):", html)
        self.assertIn("C/P wall 1000 · MP 1000", html)

    def test_header_badge_not_misleading_during_rollover_or_partial(self):
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.7,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=self.res_df,
            gamma_flip_cum=996.1,
            call_wall=1100.0,
            put_wall=950.0,
            max_pain=1010.0,
            iv_df_front=self.iv_front,
            iv_df_next=self.iv_next,
            foreign_regime="Short Covering",
            vol_time_series=[
                {"date": "2099-12-30", "atm_iv": 0.11, "rv_annualized": None},
                {"date": "2099-12-31", "atm_iv": 0.12, "rv_annualized": 0.10},
            ],
            volume_profile={"poc": 995, "vah": 1005, "val": 985, "valid_days": 10, "warmup_days": 10},
            late_session={"has_data": True, "late_fut_delta": 1.2, "late_basis_close": 0.5, "late_basis_delta": 0.1},
            next_series_info={"series": "S50H27", "settlement": 991.5, "spread": -7.2, "oi_pct": 67.3, "dte": 95, "expiry": "30 มี.ค."},
            next_series_metrics={"res_df": self.res_df, "gamma_flip_val": 964.2, "call_wall": 1000.0, "put_wall": 1000.0, "max_pain": 1000.0},
            front_dte=4,
            front_expiry="29 ธ.ค.",
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        self.assertNotIn("✅ ข้อมูลครบ", html)
        self.assertIn("⚠️ EOD/Chain ครบ", html)
        self.assertIn("ช่วง Rollover", html)
        self.assertIn("RV 1/2", html)
        self.assertIn("Next RV/VP/ท้ายตลาด n/a", html)

    def test_chart3_normalizes_gex_units_to_kthb_across_front_and_next(self):
        tiny_front = pd.DataFrame([
            {
                "strike": 990.0, "call_oi": 100, "put_oi": 200, "iv": 0.12, "gamma": 0.002,
                "call_gex_mb": 0.0002, "put_gex_mb": -0.0006, "net_gex_mb": -0.0004, "cum_gex": -0.0004,
            },
            {
                "strike": 1000.0, "call_oi": 300, "put_oi": 100, "iv": 0.11, "gamma": 0.003,
                "call_gex_mb": 0.0008, "put_gex_mb": -0.0002, "net_gex_mb": 0.0006, "cum_gex": 0.0002,
            },
        ])
        next_df = pd.DataFrame([
            {
                "strike": 980.0, "call_oi": 500, "put_oi": 1200, "iv": 0.13, "gamma": 0.002,
                "call_gex_mb": 0.002, "put_gex_mb": -0.010, "net_gex_mb": -0.008, "cum_gex": -0.008,
            },
            {
                "strike": 1000.0, "call_oi": 2000, "put_oi": 1000, "iv": 0.12, "gamma": 0.003,
                "call_gex_mb": 0.015, "put_gex_mb": -0.003, "net_gex_mb": 0.012, "cum_gex": 0.004,
            },
        ])
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.7,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=tiny_front,
            gamma_flip_cum=996.1,
            call_wall=1000.0,
            put_wall=1000.0,
            max_pain=1000.0,
            iv_df_front=self.iv_front,
            iv_df_next=self.iv_next,
            foreign_regime="Neutral",
            next_ref=991.5,
            next_series_info={"series": "S50H27", "settlement": 991.5, "spread": -7.2, "oi_pct": 67.3, "dte": 95, "expiry": "30 มี.ค."},
            next_series_metrics={
                "res_df": next_df, "gamma_flip_val": 992.0,
                "call_wall": 1000.0, "put_wall": 980.0, "max_pain": 1000.0,
            },
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read().replace(r"\u002f", "/")

        self.assertIn("Net GEX (kTHB/pt)", html)
        self.assertNotIn("Net GEX (THB/pt)", html)
        self.assertNotIn("(THB/pt)", html)

    def test_chart3_side_by_side_flip_and_cp_wall_do_not_overlap(self):
        import plotly.graph_objects as go

        fig = go.Figure()
        strikes = [950.0, 975.0, 1000.0, 1025.0, 1050.0]
        vlines = [
            {"x": 996.1, "color": "#FFD600", "text": "Flip: 996.1", "prefer": "bottom"},
            {"x": 998.7, "color": "#00E5FF", "text": "F: 998.7", "prefer": "top"},
            {"x": 1000.0, "color": "#69F0AE", "text": "Call Wall: 1000", "prefer": "top"},
            {"x": 1000.0, "color": "#FF5252", "text": "Put Wall: 1000", "prefer": "bottom"},
        ]
        pmr._add_non_overlapping_vlines(fig, vlines, strikes, plot_width_px=420.0)
        ys_by_text = {ann.text: round(float(ann.y), 3) for ann in fig.layout.annotations}
        self.assertIn("Flip: 996.1", ys_by_text)
        self.assertIn("C/P Wall: 1000", ys_by_text)
        self.assertIn("F: 998.7", ys_by_text)
        # All three nearby annotations must occupy distinct vertical tiers
        self.assertEqual(len(set(ys_by_text.values())), len(ys_by_text))

    def test_chart4_filters_illiquid_wing_and_labels_term_structure_mismatch(self):
        iv_front_wing = pd.DataFrame([
            {"strike": 950.0, "option_type": "P", "iv": 0.14, "oi": 500},
            {"strike": 1000.0, "option_type": "P", "iv": 0.12, "oi": 800},
            {"strike": 1000.0, "option_type": "C", "iv": 0.12, "oi": 900},
            {"strike": 1050.0, "option_type": "C", "iv": 0.30, "oi": 200},
            {"strike": 1100.0, "option_type": "C", "iv": 0.68, "oi": 2},    # illiquid wing >60% with OI < 10
            {"strike": 1110.0, "option_type": "P", "iv": 0.1844, "oi": 0},  # zero-OI deep-ITM theoretical settlement
            {"strike": 1150.0, "option_type": "C", "iv": 1.25, "oi": 50},   # hard cap >100%
        ])
        iv_next_term = pd.DataFrame([
            {"strike": 990.0, "option_type": "C", "iv": 0.135, "oi": 300},
            {"strike": 1000.0, "option_type": "C", "iv": 0.142, "oi": 450},
        ])
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.7,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=self.res_df,
            gamma_flip_cum=996.1,
            call_wall=1000.0,
            put_wall=1000.0,
            max_pain=1000.0,
            iv_df_front=iv_front_wing,
            iv_df_next=iv_next_term,
            foreign_regime="Neutral",
            next_ref=991.5,
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # All three outliers excluded and reported explicitly (1 spike >100%, 1 low-OI wing >60%, 1 OI=0 deep-ITM)
        self.assertIn("ตัดค่าผิดปกติ (Outlier) <code>3</code> จุด", html)
        self.assertIn("OI=0 หรือ wing &gt;<code>60%</code> ที่ OI&lt;10", html)
        # Mismatched ATM strikes explicitly labeled + matched-strike @1000 comparison shown
        self.assertIn("ATM คนละ Strike", html)
        self.assertIn("@1000 <code>12.00%</code> vs @990 <code>13.50%</code>", html)
        self.assertIn("เทียบ Strike เดียวกัน @1000", html)

    def test_chart2_separates_partial_rv_and_chart1_deadband_rollover_note(self):
        ff_near = {
            "cum_foreign_net": 5000,
            "cost_basis": 998.0,
            "z_desc": "ปกติ",
            "divergence_text": "สอดคล้องกับราคา (Confluent)",
            "series_data": [
                {"trade_date": "2099-12-30", "settlement_price": 997.5, "cost_basis": 997.2, "foreign_net": 800},
                {"trade_date": "2099-12-31", "settlement_price": 998.8, "cost_basis": 998.0, "foreign_net": 1200},
            ],
        }
        vts_partial = [
            {"date": "2099-12-29", "atm_iv": 0.120, "rv_annualized": 0.100, "bar_count": 355},
            {"date": "2099-12-30", "atm_iv": 0.125, "rv_annualized": 0.280, "bar_count": 180},
            {"date": "2099-12-31", "atm_iv": 0.130, "rv_annualized": 0.105, "bar_count": 350},
        ]
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.8,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=self.res_df,
            gamma_flip_cum=996.1,
            call_wall=1000.0,
            put_wall=950.0,
            max_pain=1000.0,
            iv_df_front=self.iv_front,
            iv_df_next=self.iv_next,
            foreign_regime="Long Build-up",
            foreign_footprint=ff_near,
            vol_time_series=vts_partial,
            next_series_info={"series": "S50H27", "settlement": 991.5, "spread": -7.3, "oi_pct": 65.0, "dte": 90, "expiry": "30 มี.ค."},
            front_dte=4,
            front_expiry="29 ธ.ค.",
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # Chart 1: |diff| = 0.8 < 2.0 -> Near Cost / Neutral + Rollover / Expiry note
        self.assertIn("Near Cost / Neutral", html)
        self.assertNotIn("สะท้อนฝั่ง Long ยังได้เปรียบ", html)
        self.assertIn("หมายเหตุ Rollover / Expiry:", html)

        # Chart 2: partial day separated, only 2/3 qualified RV days counted
        html_norm = html.replace(r"\u003c", "<")
        self.assertIn("Partial RV (<310 bars, excluded)", html_norm)
        self.assertIn("<code>2/3</code> วัน", html)
        self.assertIn("RV 2/3", html)
        self.assertIn("แยก <code>1</code> วันออกจากเส้น RV หลัก", html)

    def test_step3_dashboard_ux_subplots_dte_and_oi_share(self):
        next_res_df = pd.DataFrame([
            {
                "strike": 980.0, "call_oi": 1000, "put_oi": 2000, "iv": 0.13, "gamma": 0.002,
                "call_gex_mb": 0.5, "put_gex_mb": -1.0, "net_gex_mb": -0.5, "cum_gex": -0.5,
            },
            {
                "strike": 1000.0, "call_oi": 3000, "put_oi": 2000, "iv": 0.12, "gamma": 0.003,
                "call_gex_mb": 2.0, "put_gex_mb": -1.2, "net_gex_mb": 0.8, "cum_gex": 0.3,
            },
        ])
        # front res_df total OI = 1200+5400+4100+3800+6500+900 = 21900
        # next  res_df total OI = 1000+2000+3000+2000 = 8000 (total 29900 -> ~73.2% vs ~26.8%)
        vts = [
            {"date": "2099-12-28", "atm_iv": 0.130, "rv_annualized": 0.095, "bar_count": 355},
            {"date": "2099-12-29", "atm_iv": 0.135, "rv_annualized": 0.250, "bar_count": 150},
            {"date": "2099-12-30", "atm_iv": 0.140, "rv_annualized": 0.100, "bar_count": 340},
        ]
        html_path = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=998.8,
            front_series="S50Z26",
            next_series="S50H27",
            res_df=self.res_df,
            gamma_flip_cum=996.1,
            call_wall=1000.0,
            put_wall=950.0,
            max_pain=1000.0,
            iv_df_front=self.iv_front,
            iv_df_next=self.iv_next,
            foreign_regime="Long Build-up",
            foreign_footprint=self.foreign_footprint,
            vol_time_series=vts,
            next_ref=991.5,
            next_series_info={"series": "S50H27", "settlement": 991.5, "spread": -7.3, "oi_pct": 65.0, "dte": 90, "expiry": "30 มี.ค."},
            next_series_metrics={
                "res_df": next_res_df, "gamma_flip_val": 992.0,
                "call_wall": 1000.0, "put_wall": 980.0, "max_pain": 1000.0,
            },
            front_dte=4,
            front_expiry="29 ธ.ค.",
            write_public_index=False,
        )
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()

        # All 5 chart cards have DTE/Expiry subtitle row
        self.assertEqual(len(re.findall(r'class="chart-dte-row"', html)), 5)
        self.assertIn("S50Z26 · DTE ~4d · Exp 29 ธ.ค.", html)
        self.assertIn("S50H27 · DTE ~90d · Exp 30 มี.ค.", html)

        # Chart 1: 2-row subplot (lower Foreign Net subplot) + Research Note + expiry marker
        self.assertIn("yaxis2", html)
        self.assertIn("research/foreign_flow_hypothesis.py", html)
        self.assertIn("S50Z26 Exp 29", html)

        # Chart 2: IV - RV Spread lower subplot + RV Coverage & DTE BEFORE IV-RV Spread takeaway
        self.assertIn("IV - RV Spread (vol pts)", html)
        c2_cov_idx = html.index("RV Coverage &amp; DTE:")
        c2_spread_idx = html.index("IV–RV Spread (2099-12-30):")
        self.assertLess(c2_cov_idx, c2_spread_idx)
        self.assertIn("<code>2/3</code> วัน", html)

        # Chart 5: % OI share in panel subheaders and Takeaways
        self.assertIn("OI Share 73.2%", html)
        self.assertIn("OI Share 26.8%", html)
        self.assertIn("สัดส่วน OI: <code>73.2%</code>", html)
        self.assertIn("สัดส่วน OI: <code>26.8%</code>", html)

    def test_chart4_single_series_title_and_metadata_match_t0(self):
        td = "2026-12-29"
        report_file = f"premarket_report_{td}.html"
        try:
            html_path = pmr.build_interactive_dashboard(
                trade_date=td,
                futures_ref=1008.4,
                front_series="S50H27",
                next_series="S50H27",
                res_df=self.res_df,
                gamma_flip_cum=996.1,
                call_wall=1050.0,
                put_wall=950.0,
                max_pain=1000.0,
                iv_df_front=self.iv_front,
                iv_df_next=pd.DataFrame(),
                foreign_regime="Short Covering",
                front_dte=91,
                front_expiry="30 มี.ค.",
                generated_at_bkk="07:33",
                write_public_index=False,
            )
            with open(html_path, "r", encoding="utf-8") as f:
                html = f.read()

            self.assertIn(f"<title>SET50 Pre-Market Quant Radar | {td}</title>", html)
            self.assertIn(f"As of EOD <strong>{td}</strong>", html)
            self.assertIn("Generated 07:33 ICT", html)
            self.assertIn("Ref Futures (<strong>S50H27</strong>): <strong>1008.4</strong>", html)
            self.assertIn("4. Implied Volatility Smile &amp; Skew Curve — S50H27", html)
            self.assertNotIn("Front (S50H27) vs Next (S50H27)", html)
            self.assertEqual(re.findall(r'id="chart-card-(\d+)"', html), ["1", "2", "3", "4", "5"])
        finally:
            if os.path.exists(report_file):
                os.remove(report_file)

    def test_exec_summary_above_chart1_and_s50m27_auto_transition(self):
        # 1) S50M27 has no options IV yet -> stays cleanly single-series S50H27
        html_single = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=1008.4,
            front_series="S50H27",
            next_series="S50M27",
            res_df=self.res_df,
            gamma_flip_cum=978.0,
            call_wall=1000.0,   # differs from peak positive GEX strike (920)
            put_wall=920.0,
            max_pain=1000.0,
            iv_df_front=self.iv_front,
            iv_df_next=pd.DataFrame(),
            foreign_regime="Short Covering",
            upper_1sd=1015.8,
            lower_1sd=1001.0,
            foreign_footprint=self.foreign_footprint,
            vol_time_series=self.vol_time_series,
            front_dte=91,
            front_expiry="30 มี.ค.",
            write_public_index=False,
        )
        with open(html_single, "r", encoding="utf-8") as f:
            h1 = f.read()

        # 0. Executive Summary sits BEFORE Chart 1
        self.assertIn("0. Executive Summary", h1)
        self.assertLess(h1.index('id="exec-summary-card"'), h1.index('id="chart-card-1"'))
        self.assertIn("Short Covering", h1.split('id="chart-card-1"', 1)[0])
        # Chart 3 explains OI-based Call/Put Wall vs peak Net GEX strike difference
        self.assertIn("Call/Put Wall อิง OI สูงสุด", h1)
        # No S50M27 IV curve -> Chart 4 stays single-series S50H27
        self.assertIn("4. Implied Volatility Smile &amp; Skew Curve — S50H27", h1)
        self.assertNotIn("Front (S50H27) vs Next (S50M27)", h1)

        # 2) Once S50M27 has solvable IVs & metrics -> auto switches to dual-series S50H27 vs S50M27
        m27_res = pd.DataFrame([
            {"strike": 980.0, "call_oi": 100, "put_oi": 200, "iv": 0.13, "gamma": 0.002,
             "call_gex_mb": 0.2, "put_gex_mb": -0.4, "net_gex_mb": -0.2, "cum_gex": -0.2},
            {"strike": 1000.0, "call_oi": 400, "put_oi": 150, "iv": 0.12, "gamma": 0.003,
             "call_gex_mb": 0.9, "put_gex_mb": -0.3, "net_gex_mb": 0.6, "cum_gex": 0.4},
        ])
        m27_iv = pd.DataFrame([
            {"strike": 1000.0, "option_type": "C", "iv": 0.125, "oi": 250},
        ])
        html_dual = pmr.build_interactive_dashboard(
            trade_date=self.trade_date,
            futures_ref=1008.4,
            front_series="S50H27",
            next_series="S50M27",
            res_df=self.res_df,
            gamma_flip_cum=978.0,
            call_wall=1000.0,
            put_wall=920.0,
            max_pain=1000.0,
            iv_df_front=self.iv_front,
            iv_df_next=m27_iv,
            foreign_regime="Short Covering",
            next_ref=1002.0,
            next_series_info={"series": "S50M27", "settlement": 1002.0, "spread": -6.4, "oi_pct": 18.0, "dte": 181, "expiry": "29 มิ.ย."},
            next_series_metrics={"res_df": m27_res, "gamma_flip_val": 988.0, "call_wall": 1000.0, "put_wall": 980.0, "max_pain": 1000.0},
            front_dte=91,
            front_expiry="30 มี.ค.",
            write_public_index=False,
        )
        with open(html_dual, "r", encoding="utf-8") as f:
            h2 = f.read()

        self.assertIn("Front (S50H27) vs Next (S50M27)", h2)
        self.assertIn('data-series-grid="3"', h2)
        self.assertIn('data-series-grid="5"', h2)
        self.assertIn("S50M27 · DTE ~181d · Exp 29 มิ.ย.", h2)

    def test_redesigned_exec_summary_and_offline_validation_json(self):
        import json
        import tempfile

        val_payload = {
            "series": "S50Z26",
            "generated_at_bkk": "2026-12-29 18:00:00",
            "source": "fixture",
            "results": {
                "n_sessions": 62,
                "date_range": ["2026-10-01", "2026-12-29"],
                "effectiveness": {
                    "call_wall": {"touched": 12, "reversal_rate_pct": 66.7, "breakout_rate_pct": 16.7},
                    "put_wall": {"touched": 9, "reversal_rate_pct": 55.6, "breakout_rate_pct": 22.2},
                    "gamma_flip": {"touched": 28, "reversal_rate_pct": 60.7, "breakout_rate_pct": 14.3},
                    "max_pain": {"touched": 10, "reversal_rate_pct": 70.0, "breakout_rate_pct": 10.0},
                },
            },
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
            json.dump(val_payload, tf)
            tmp_json_path = tf.name

        try:
            loaded = pmr._load_validation_report_json(tmp_json_path)
            self.assertIsNotNone(loaded)

            # Single-series mode with DQ warning + offline validation note
            with patch.object(pmr, "execute_turso_sql", side_effect=AssertionError("Must not query Turso")):
                html_single = pmr.build_interactive_dashboard(
                    trade_date=self.trade_date,
                    futures_ref=1008.4,
                    front_series="S50H27",
                    next_series="S50H27",
                    res_df=self.res_df,
                    gamma_flip_cum=978.0,
                    call_wall=1000.0,
                    put_wall=920.0,
                    max_pain=1000.0,
                    iv_df_front=self.iv_front,
                    iv_df_next=pd.DataFrame(),
                    foreign_regime="Short Covering",
                    upper_1sd=1015.8,
                    lower_1sd=1001.0,
                    foreign_footprint=self.foreign_footprint,
                    vol_time_series=self.vol_time_series,
                    volume_profile={"poc": None, "vah": None, "val": None, "valid_days": 0, "warmup_days": 20},
                    front_dte=91,
                    front_expiry="30 มี.ค.",
                    tactical_levels={"sup_1": 1000, "sup_2": 980, "res_1": 1020, "res_2": 1040},
                    validation_report=loaded,
                    write_public_index=False,
                )
            with open(html_single, "r", encoding="utf-8") as f:
                hs = f.read()

            self.assertIn("Single-Series: S50H27", hs)
            self.assertIn('class="exec-kpi-strip"', hs)
            self.assertEqual(hs.count('class="exec-kpi"'), 4)  # exactly 4 KPI cards (no orphaned 5th card)
            self.assertIn('class="exec-leg exec-leg-long"', hs)
            self.assertIn('class="exec-leg exec-leg-short"', hs)
            self.assertIn('class="exec-guard-bar"', hs)
            self.assertIn('class="exec-dq-bar"', hs)
            # VP 0/5 appears in top bar only — not duplicated inside exec-dq-bar
            es_sec = hs.split('id="exec-summary-card"', 1)[1].split('id="chart-card-1"', 1)[0]
            self.assertIn("VP 0/5", hs.split('id="exec-summary-card"', 1)[0])
            self.assertNotIn("VP 0/5", es_sec)
            self.assertIn("ข้อมูลย้อนหลังซีรีส์ S50Z26", es_sec)
            self.assertIn("ชุดข้อมูลทดสอบ (62 วัน)", es_sec)
            self.assertNotIn("CW rev", es_sec)
            self.assertNotIn("MP rev", es_sec)
            self.assertIn("จุดเปลี่ยนเกม", es_sec)
            self.assertIn("กำแพง OI", es_sec)
            self.assertIn("vs แกว่งจริง", es_sec)

            # Dual-series mode with S50M27 metrics & tactical levels
            m27_res = pd.DataFrame([
                {"strike": 980.0, "call_oi": 100, "put_oi": 200, "iv": 0.13, "gamma": 0.002,
                 "call_gex_mb": 0.2, "put_gex_mb": -0.4, "net_gex_mb": -0.2, "cum_gex": -0.2},
                {"strike": 1000.0, "call_oi": 400, "put_oi": 150, "iv": 0.12, "gamma": 0.003,
                 "call_gex_mb": 0.9, "put_gex_mb": -0.3, "net_gex_mb": 0.6, "cum_gex": 0.4},
            ])
            html_dual = pmr.build_interactive_dashboard(
                trade_date=self.trade_date,
                futures_ref=1008.4,
                front_series="S50H27",
                next_series="S50M27",
                res_df=self.res_df,
                gamma_flip_cum=978.0,
                call_wall=1000.0,
                put_wall=920.0,
                max_pain=1000.0,
                iv_df_front=self.iv_front,
                iv_df_next=pd.DataFrame([{"strike": 1000.0, "option_type": "C", "iv": 0.125, "oi": 250}]),
                foreign_regime="Short Covering",
                next_ref=1002.0,
                next_series_info={"series": "S50M27", "settlement": 1002.0, "spread": -6.4, "oi_pct": 18.0, "dte": 181, "expiry": "29 มิ.ย."},
                next_series_metrics={
                    "res_df": m27_res, "gamma_flip_val": 988.0, "call_wall": 1000.0, "put_wall": 980.0, "max_pain": 1000.0,
                    "lower_1sd": 994.0, "upper_1sd": 1010.0,
                    "tactical_levels": {"sup_1": 990, "sup_2": 975, "res_1": 1015, "res_2": 1030},
                },
                front_dte=91,
                front_expiry="30 มี.ค.",
                write_public_index=False,
            )
            with open(html_dual, "r", encoding="utf-8") as f:
                hd = f.read()

            self.assertIn("Dual-Series: S50H27 + S50M27", hd)
            self.assertIn('class="exec-sub-next"', hd)
            self.assertIn("S50M27 <code>1002.0</code> · ~181d · Spread -6.4", hd)
            self.assertIn("exec-playbook-next", hd)
        finally:
            if os.path.exists(tmp_json_path):
                os.remove(tmp_json_path)

    def test_series_validation_archive_collapsed_ordering_and_badges(self):
        import json
        import shutil
        import tempfile

        tmp_dir = tempfile.mkdtemp(prefix="tfex_val_arch_")
        try:
            z26 = {
                "series": "S50Z26",
                "generated_at_bkk": "2026-12-29 18:00:00",
                "source": "turso",
                "results": {
                    "n_sessions": 60,
                    "date_range": ["2026-10-01", "2026-12-29"],
                    "rollover_split": {"rollover": 3, "non_rollover": 57},
                    "correlations": {"gamma_flip vs max_pain": {"n": 60, "pearson_r": 0.742}},
                    "effectiveness": {"gamma_flip": {"touched": 20, "reversal_rate_pct": 65.0, "breakout_rate_pct": 15.0}},
                },
            }
            h27 = {
                "series": "S50H27",
                "window_mode": "front_month",
                "total_db_sessions": 90,
                "front_month_sessions": 28,
                "rollover_sessions": 2,
                "generated_at_bkk": "2027-03-30 18:00:00",
                "source": "turso",
                "results": {
                    "n_sessions": 28,
                    "window_mode": "front_month",
                    "total_db_sessions": 90,
                    "front_month_sessions": 28,
                    "rollover_sessions": 2,
                    "date_range": ["2027-01-05", "2027-03-30"],
                    "rollover_split": {"rollover": 2, "non_rollover": 26},
                    "correlations": {"gamma_flip vs max_pain": {"n": 28, "pearson_r": 0.512}},
                    "effectiveness": {"gamma_flip": {"touched": 11, "reversal_rate_pct": 54.5, "breakout_rate_pct": 18.2}},
                },
            }
            fix_rep = {
                "series": "S50U26",
                "generated_at_bkk": "2026-09-29 18:00:00",
                "source": "fixture",
                "warnings": ["Running on synthetic deterministic fixture (--fixture)"],
                "results": {
                    "n_sessions": 45,
                    "date_range": ["2026-07-01", "2026-09-29"],
                    "rollover_split": {"rollover": 2, "non_rollover": 43},
                    "correlations": {"gamma_flip vs max_pain": {"n": 45, "pearson_r": 0.881}},
                    "effectiveness": {"gamma_flip": {"touched": 14, "reversal_rate_pct": 71.4, "breakout_rate_pct": 7.1}},
                },
            }
            # Write in deliberately scrambled order
            for fname, payload in [
                ("S50Z26_validation.json", z26),
                ("S50U26_validation.json", fix_rep),
                ("S50H27_validation.json", h27),
            ]:
                with open(os.path.join(tmp_dir, fname), "w", encoding="utf-8") as f:
                    json.dump(payload, f)

            loaded = pmr._load_validation_reports_dir(tmp_dir)
            self.assertEqual([r["series"] for r in loaded], ["S50H27", "S50Z26", "S50U26"])

            with patch.object(pmr, "execute_turso_sql", side_effect=AssertionError("Must not query Turso")):
                html_path = pmr.build_interactive_dashboard(
                    trade_date=self.trade_date,
                    futures_ref=1008.4,
                    front_series="S50H27",
                    next_series="S50H27",
                    res_df=self.res_df,
                    gamma_flip_cum=978.0,
                    call_wall=1000.0,
                    put_wall=920.0,
                    max_pain=1000.0,
                    iv_df_front=self.iv_front,
                    iv_df_next=pd.DataFrame(),
                    foreign_regime="Short Covering",
                    validation_reports=loaded,
                    write_public_index=False,
                )
            with open(html_path, "r", encoding="utf-8") as f:
                html = f.read()

            # Strictly placed AFTER Chart 5 and collapsed by default (no open attribute)
            c5_idx = html.index('id="chart-card-5"')
            arch_idx = html.index('id="validation-archive-card"')
            self.assertGreater(arch_idx, c5_idx)
            self.assertIn('<details class="archive-details" id="validation-archive">', html)
            self.assertIn("6. Series Validation Archive (สรุปย้อนหลังรายซีรีส์)", html)
            self.assertIn("3 ซีรีส์ · ล่าสุด: S50H27", html)

            # Plain-Thai table headers
            arch_sec = html[arch_idx:]
            for th in (
                "<th>ซีรีส์</th>",
                "<th>จำนวนวัน</th>",
                "<th>ช่วงวันที่</th>",
                "<th>วันเปลี่ยนซีรีส์</th>",
                "<th>จุดเปลี่ยนเกม vs จุดดึงราคา</th>",
                "<th>แตะแล้วเด้ง / ทะลุ</th>",
                "<th>ความน่าเชื่อถือ</th>",
            ):
                self.assertIn(th, arch_sec)

            # Table row ordering: S50H27 before S50Z26 before S50U26
            self.assertLess(arch_sec.index("<td><strong>S50H27</strong></td>"), arch_sec.index("<td><strong>S50Z26</strong></td>"))
            self.assertLess(arch_sec.index("<td><strong>S50Z26</strong></td>"), arch_sec.index("<td><strong>S50U26</strong></td>"))

            # Plain-Thai confidence badges, row hint & fixture warning
            self.assertIn("ข้อมูลน้อย / ระวัง", arch_sec)
            self.assertIn("ข้อมูลจริง · ≥40 วัน", arch_sec)
            self.assertIn("ข้อมูลจำลอง (ทดสอบ)", arch_sec)
            self.assertIn("พบข้อมูลทดสอบ (Fixture)", arch_sec)
            self.assertIn("แตะน้อยเกินจะเชื่อเป็นกำแพงแข็ง", arch_sec)
            self.assertIn("เฉพาะช่วงซีรีส์หลัก", arch_sec)
            self.assertIn("รวมวันเปลี่ยนซีรีส์ 2 วัน", arch_sec)
            self.assertIn("จาก DB 90 วัน", arch_sec)

            # Per-series collapsed <details> directly under each row (no open attribute)
            self.assertEqual(arch_sec.count('<details class="archive-series-detail">'), 3)
            self.assertNotIn('<details class="archive-series-detail" open', arch_sec)
            for ser in ("S50H27", "S50Z26", "S50U26"):
                self.assertIn(f"ดูสรุปสถิติและการตีความ · {ser}", arch_sec)
            # All 3 plain-Thai blocks inside each dropdown
            self.assertEqual(arch_sec.count('<div class="archive-detail-title">สถิติ</div>'), 3)
            self.assertEqual(arch_sec.count('<div class="archive-detail-title">วิเคราะห์เชิงสถิติ</div>'), 3)
            self.assertEqual(arch_sec.count('<div class="archive-detail-title">มุมเทรดเดอร์</div>'), 3)
            # Missing optional JSON fields (CW/PW/MP and total_db_sessions on Z26/U26) fall back to n/a
            self.assertIn("CW (กำแพง Call):</strong> เด้ง n/a / ทะลุ n/a (แตะ n/a)", arch_sec)
            self.assertIn("ช่วงซีรีส์หลัก / DB รวม:</strong> 60 วัน / n/a", arch_sec)
            # Sample-size / touch-count checks and actionable trader notes
            self.assertIn("จำนวนวันน้อย (28 &lt; 40 วัน)", arch_sec)
            self.assertIn("t=11 &lt; 15", arch_sec)
            self.assertIn("ห้ามใช้ตัวเลขชุดนี้วางแผนเทรดจริง", arch_sec)
            self.assertIn("ใช้เป็นโซนเฝ้าดูประกอบเท่านั้น", arch_sec)

            # Collapsed glossary <details> (no open attribute) mapped directly to visible Thai columns, no rho bullet
            self.assertIn('<details class="archive-glossary" id="archive-glossary">', arch_sec)
            glossary_sec = arch_sec.split('id="archive-glossary"', 1)[1].split("</details>", 1)[0]
            self.assertIn("ดูคำอธิบายคอลัมน์ในตาราง", glossary_sec)
            self.assertIn("Front-month only", glossary_sec)
            for col_lbl in (
                "จำนวนวัน (<code>n</code>)",
                "วันเปลี่ยนซีรีส์",
                "จุดเปลี่ยนเกม vs จุดดึงราคา (<code>r</code>)",
                "แตะแล้วเด้ง / ทะลุ (<code>t</code>)",
                "ความน่าเชื่อถือ",
            ):
                self.assertIn(col_lbl, glossary_sec)
            self.assertNotIn("rho", glossary_sec.lower())
            self.assertNotIn("spearman", glossary_sec.lower())

            # Executive Summary note picks latest live report (S50H27) with plain-Thai small-n warning
            es_sec = html.split('id="exec-summary-card"', 1)[1].split('id="chart-card-1"', 1)[0]
            self.assertIn("ข้อมูลย้อนหลังซีรีส์ S50H27", es_sec)
            self.assertIn("ข้อมูลยังน้อย (28 วัน &lt; 40 วัน)", es_sec)
            self.assertNotIn("GF rev", es_sec)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_hybrid_next_series_readiness_gate_boundaries(self):
        # Verify default constants
        self.assertEqual(pmr.MIN_NEXT_SERIES_DAYS, 20)
        self.assertEqual(pmr.MIN_NEXT_SERIES_STRIKES, 6)
        self.assertEqual(pmr.MIN_NEXT_SERIES_TOTAL_OI, 500)

        def _make_next_iv(n_strikes: int, oi_per_strike: int) -> pd.DataFrame:
            return pd.DataFrame([
                {"strike": 980.0 + i * 10.0, "option_type": "C", "iv": 0.13 + i * 0.002, "oi": oi_per_strike}
                for i in range(n_strikes)
            ])

        def _make_next_res(n_strikes: int, call_oi: int, put_oi: int) -> pd.DataFrame:
            return pd.DataFrame([
                {
                    "strike": 980.0 + i * 10.0,
                    "call_oi": call_oi,
                    "put_oi": put_oi,
                    "iv": 0.13,
                    "gamma": 0.002,
                    "call_gex_mb": 0.5,
                    "put_gex_mb": -0.4,
                    "net_gex_mb": 0.1,
                    "cum_gex": 0.1 * (i + 1),
                }
                for i in range(n_strikes)
            ])

        def _render_pair(history_days: int, iv_df: pd.DataFrame, res_df: pd.DataFrame):
            readiness = pmr.evaluate_next_series_readiness(
                front_series="S50H27",
                next_series="S50M27",
                history_days=history_days,
                iv_df_next=iv_df,
                res_df_next=res_df,
            )
            info = {
                "series": "S50M27",
                "settlement": 1002.0,
                "spread": -6.4,
                "oi_pct": 18.0,
                "dte": 181,
                "expiry": "29 มิ.ย.",
                "history_days": history_days,
                "readiness": readiness,
                "atm_iv": 0.132,
                "expected_move_1d": 8.0,
                "upper_1sd": 1010.0,
                "lower_1sd": 994.0,
                "max_pain": 1000.0,
                "call_wall": 1020.0,
                "put_wall": 990.0,
                "gamma_flip_val": 998.0,
                "is_positive_gamma": True,
                "tactical_levels": {"sup_2": 980.0, "sup_1": 990.0, "res_1": 1010.0, "res_2": 1020.0},
            }
            metrics = {
                "res_df": res_df,
                "gamma_flip_val": 998.0,
                "call_wall": 1020.0,
                "put_wall": 990.0,
                "max_pain": 1000.0,
                "upper_1sd": 1010.0,
                "lower_1sd": 994.0,
                "tactical_levels": info["tactical_levels"],
            }
            html_path = pmr.build_interactive_dashboard(
                trade_date=self.trade_date,
                futures_ref=1008.4,
                front_series="S50H27",
                next_series="S50M27",
                res_df=self.res_df,
                gamma_flip_cum=1002.0,
                call_wall=1020.0,
                put_wall=990.0,
                max_pain=1000.0,
                iv_df_front=self.iv_front,
                iv_df_next=iv_df,
                foreign_regime="Short Covering",
                upper_1sd=1016.0,
                lower_1sd=1000.0,
                foreign_footprint=self.foreign_footprint,
                vol_time_series=self.vol_time_series,
                write_public_index=False,
                next_ref=1002.0,
                next_series_info=info,
                next_series_metrics=metrics,
                front_dte=90,
                front_expiry="30 มี.ค.",
                generated_at_bkk="07:30",
                next_series_readiness=readiness,
            )
            with open(html_path, "r", encoding="utf-8") as f:
                html_out = f.read()
            tg_out = pmr.generate_thai_trading_playbook(
                trade_date=self.trade_date,
                as_of_time_bkk="07:30",
                futures_ref=1008.4,
                front_series="S50H27",
                atm_iv=0.12,
                expected_move_1d=8.0,
                upper_1sd=1016.0,
                lower_1sd=1000.0,
                tactical_levels={"sup_2": 990.0, "sup_1": 1000.0, "res_1": 1020.0, "res_2": 1030.0},
                max_pain=1000.0,
                call_wall=1020.0,
                put_wall=990.0,
                gamma_flip_val=1002.0,
                is_positive_gamma=True,
                gamma_zone_title="Positive Gamma",
                gamma_desc="desc",
                total_net_gex=1.2,
                foreign_net=1500,
                delta_oi=500,
                inst_net=-500,
                local_net=-1000,
                flow_regime="New Long",
                flow_emoji="🟢",
                foreign_footprint=self.foreign_footprint,
                next_series_info=info,
                front_dte=90,
                front_expiry="30 มี.ค.",
                next_series_readiness=readiness,
            )
            return readiness, html_out, tg_out

        # (a) < 20 days stays single-series even with >= 6 strikes and OI >= 500
        iv_ok = _make_next_iv(6, 100)
        res_ok = _make_next_res(6, 50, 50)  # total OI = 600
        r_a, html_a, tg_a = _render_pair(19, iv_ok, res_ok)
        self.assertFalse(r_a["ready"])
        self.assertFalse(pmr.is_next_series_ready("S50H27", "S50M27", 19, iv_ok, res_ok))
        self.assertIn("Single-Series: S50H27", html_a)
        self.assertNotIn("Dual-Series: S50H27 + S50M27", html_a)
        self.assertNotIn('data-series-grid="3"', html_a)
        self.assertNotIn("Front (S50H27) vs Next (S50M27)", html_a)
        self.assertIn("S50M27 รอข้อมูลพร้อม: 19/20d · 6/6 strikes · OI 600/500", html_a)
        self.assertIn("S50M27 รอข้อมูลพร้อม: 19/20d · 6/6 strikes · OI 600/500", tg_a)
        self.assertNotIn("M27-H27", tg_a)
        self.assertEqual(self._count_rendered_plotly_plots(html_a), 5)

        # (b) >= 20 days and OI >= 500 but < 6 valid strikes stays single-series
        iv_few = _make_next_iv(5, 120)
        res_few = _make_next_res(5, 60, 60)  # total OI = 600
        r_b, html_b, tg_b = _render_pair(20, iv_few, res_few)
        self.assertFalse(r_b["ready"])
        self.assertFalse(pmr.is_next_series_ready("S50H27", "S50M27", 20, iv_few, res_few))
        self.assertIn("Single-Series: S50H27", html_b)
        self.assertNotIn('data-series-grid="5"', html_b)
        self.assertIn("S50M27 รอข้อมูลพร้อม: 20/20d · 5/6 strikes · OI 600/500", html_b)
        self.assertIn("S50M27 รอข้อมูลพร้อม: 20/20d · 5/6 strikes · OI 600/500", tg_b)
        self.assertNotIn("M27-H27", tg_b)
        self.assertEqual(self._count_rendered_plotly_plots(html_b), 5)

        # (c) >= 20 days and >= 6 strikes but total OI < 500 stays single-series
        iv_low_oi = _make_next_iv(6, 80)
        res_low_oi = _make_next_res(6, 40, 40)  # total OI = 480
        r_c, html_c, tg_c = _render_pair(25, iv_low_oi, res_low_oi)
        self.assertFalse(r_c["ready"])
        self.assertFalse(pmr.is_next_series_ready("S50H27", "S50M27", 25, iv_low_oi, res_low_oi))
        self.assertIn("Single-Series: S50H27", html_c)
        self.assertNotIn("switchSeries('both')", html_c)
        self.assertIn("S50M27 รอข้อมูลพร้อม: 25/20d · 6/6 strikes · OI 480/500", html_c)
        self.assertIn("S50M27 รอข้อมูลพร้อม: 25/20d · 6/6 strikes · OI 480/500", tg_c)
        self.assertNotIn("M27-H27", tg_c)
        self.assertEqual(self._count_rendered_plotly_plots(html_c), 5)

        # (d) All 3 thresholds met switches cleanly to dual-series across ALL surfaces
        r_d, html_d, tg_d = _render_pair(20, iv_ok, res_ok)
        self.assertTrue(r_d["ready"])
        self.assertTrue(pmr.is_next_series_ready("S50H27", "S50M27", 20, iv_ok, res_ok))
        self.assertIn("Dual-Series: S50H27 + S50M27", html_d)
        self.assertIn("switchSeries('both')", html_d)
        self.assertIn('data-series-grid="3"', html_d)
        self.assertIn('data-series-grid="5"', html_d)
        self.assertIn("Front (S50H27) vs Next (S50M27)", html_d)
        self.assertNotIn("S50M27 รอข้อมูลพร้อม", html_d)
        self.assertNotIn("S50M27 รอข้อมูลพร้อม", tg_d)
        self.assertIn("[M27-H27]", tg_d)
        self.assertIn("S50M27", tg_d)
        self.assertEqual(self._count_rendered_plotly_plots(html_d), 7)


if __name__ == "__main__":
    unittest.main()
