import math
import os
import re
import unittest
from unittest.mock import patch

import pandas as pd

import pre_market_radar as pmr


class TestDashboardLayout(unittest.TestCase):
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
        self.assertEqual(len(re.findall(r"Plotly\.newPlot\(", html)), 5)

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


if __name__ == "__main__":
    unittest.main()
